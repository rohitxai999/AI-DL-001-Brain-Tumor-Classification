
import os
from html import escape
from datetime import datetime
import uuid
import csv
import numpy as np
import tensorflow as tf
import cv2

from flask import (
    Flask, render_template, request,
    send_from_directory
)
from PIL import Image
from werkzeug.utils import secure_filename

APP_PATH = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    APP_PATH, "..", "Models", "resnet50_best_newsplit.keras"
)

UPLOAD_FOLDER = os.path.join(APP_PATH, "static", "uploads")
RESULT_FOLDER = os.path.join(APP_PATH, "static", "results")
REPORT_FOLDER = os.path.join(APP_PATH, "reports")

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_BATCH_IMAGES = 20

for folder in [UPLOAD_FOLDER, RESULT_FOLDER, REPORT_FOLDER]:
    os.makedirs(folder, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

model = tf.keras.models.load_model(MODEL_PATH)

base_model = model.get_layer("resnet50")
target_layer = base_model.get_layer("conv5_block3_out")

grad_model = tf.keras.Model(
    inputs=base_model.input,
    outputs=target_layer.output
)

print("ResNet50 model loaded successfully!")
print("Grad-CAM initialized successfully!")
print("Batch prediction initialized successfully!")


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)

    processed = tf.keras.applications.resnet50.preprocess_input(
        image_array.copy()
    )

    return np.expand_dims(processed, axis=0), image


def predict_image(image_path):
    processed_image, original_image = preprocess_image(image_path)

    predictions = model.predict(processed_image, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(predictions[predicted_index]) * 100

    return (
        predicted_class,
        confidence,
        predicted_index,
        processed_image,
        original_image
    )


def generate_gradcam(processed_image, original_image, class_index):
    image_tensor = tf.convert_to_tensor(processed_image)

    with tf.GradientTape() as tape:
        conv_outputs = grad_model(image_tensor, training=False)
        tape.watch(conv_outputs)

        x = model.get_layer("global_average_pooling2d_1")(conv_outputs)
        x = model.get_layer("dense_2")(x)
        x = model.get_layer("dropout_1")(x, training=False)
        predictions = model.get_layer("dense_3")(x)

        class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, conv_outputs)

    pooled_gradients = tf.reduce_mean(
        gradients, axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    heatmap = cv2.resize(heatmap.numpy(), (224, 224))

    heatmap = np.uint8(255 * heatmap)

    colored_heatmap = cv2.applyColorMap(
        heatmap, cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap, cv2.COLOR_BGR2RGB
    )

    original_array = np.array(original_image)

    overlay = cv2.addWeighted(
        original_array, 0.6,
        colored_heatmap, 0.4, 0
    )

    return Image.fromarray(overlay)


# SINGLE IMAGE PREDICTION
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    image_path = None
    gradcam_path = None
    error = None

    if request.method == "POST":
        if "file" not in request.files:
            error = "Please select an MRI image."
        else:
            file = request.files["file"]

            if file.filename == "":
                error = "No image selected."
            elif not allowed_file(file.filename):
                error = "Only PNG, JPG and JPEG images are allowed."
            else:
                try:
                    filename = secure_filename(file.filename)
                    unique_name = f"{uuid.uuid4().hex}_{filename}"
                    save_path = os.path.join(UPLOAD_FOLDER, unique_name)
                    file.save(save_path)

                    (
                        result,
                        confidence,
                        class_index,
                        processed_image,
                        original_image
                    ) = predict_image(save_path)

                    image_path = f"uploads/{unique_name}"

                    gradcam_image = generate_gradcam(
                        processed_image,
                        original_image,
                        class_index
                    )

                    gradcam_filename = f"gradcam_{uuid.uuid4().hex}.png"
                    gradcam_image.save(
                        os.path.join(RESULT_FOLDER, gradcam_filename)
                    )

                    gradcam_path = f"results/{gradcam_filename}"

                except Exception as e:
                    print("Prediction error:", str(e))
                    error = "Unable to process this image. Please try another image."

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        image_path=image_path,
        gradcam_path=gradcam_path,
        error=error
    )



# BATCH IMAGE PREDICTION
@app.route("/batch", methods=["POST"])
def batch_prediction():
    files = request.files.getlist("files")

    selected_files = [
        file for file in files if file and file.filename
    ]

    if not selected_files:
        return render_template(
            "index.html",
            error="Please select at least one MRI image."
        )

    if len(selected_files) > MAX_BATCH_IMAGES:
        return render_template(
            "index.html",
            error=f"Maximum {MAX_BATCH_IMAGES} images are allowed per batch."
        )

    batch_results = []

    for file in selected_files:
        filename = secure_filename(file.filename)

        if not allowed_file(filename):
            batch_results.append({
                "filename": filename,
                "predicted_class": "Not processed",
                "confidence": "-",
                "status": "Unsupported file type"
            })
            continue

        try:
            unique_name = f"{uuid.uuid4().hex}_{filename}"
            save_path = os.path.join(UPLOAD_FOLDER, unique_name)
            file.save(save_path)

            predicted_class, confidence, _, _, _ = predict_image(save_path)

            batch_results.append({
                "filename": filename,
                "predicted_class": predicted_class,
                "confidence": round(confidence, 2),
                "status": "Processed"
            })

        except Exception as e:
            print("Batch prediction error:", filename, str(e))

            batch_results.append({
                "filename": filename,
                "predicted_class": "Error",
                "confidence": "-",
                "status": "Processing failed"
            })

    # Create CSV report
    report_filename = f"batch_report_{uuid.uuid4().hex}.csv"
    report_path = os.path.join(REPORT_FOLDER, report_filename)

    with open(report_path, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "Filename",
            "Predicted Class",
            "Confidence (%)",
            "Status"
        ]

        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for item in batch_results:
            writer.writerow({
                "Filename": item["filename"],
                "Predicted Class": item["predicted_class"],
                "Confidence (%)": item["confidence"],
                "Status": item["status"]
            })

    # Create HTML report
    html_filename = f"batch_report_{uuid.uuid4().hex}.html"
    html_path = os.path.join(REPORT_FOLDER, html_filename)

    rows = ""

    for item in batch_results:
        rows += f"""
        <tr>
            <td>{escape(str(item['filename']))}</td>
            <td>{escape(str(item['predicted_class']))}</td>
            <td>{escape(str(item['confidence']))}%</td>
            <td>{escape(str(item['status']))}</td>
        </tr>
        """

    successful = sum(
        1 for item in batch_results
        if item["status"] == "Processed"
    )

    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Brain Tumor Classification Report</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 40px;
                background: #f4f6fb;
            }}
            h1 {{ color: #174ea6; }}
            table {{
                width: 100%;
                border-collapse: collapse;
                background: white;
            }}
            th, td {{
                border: 1px solid #ccc;
                padding: 12px;
                text-align: center;
            }}
            th {{
                background: #2563eb;
                color: white;
            }}
            .disclaimer {{
                margin-top: 30px;
                color: #555;
            }}
        </style>
    </head>
    <body>
        <h1>Brain Tumor Classification Report</h1>
        <p>Generated: {datetime.now().strftime("%d-%m-%Y %H:%M:%S")}</p>
        <p>Total images: {len(batch_results)}</p>
        <p>Successfully processed: {successful}</p>

        <table>
            <tr>
                <th>Filename</th>
                <th>Predicted Class</th>
                <th>Confidence</th>
                <th>Status</th>
            </tr>
            {rows}
        </table>

        <p class="disclaimer">
            Disclaimer: This application is for educational and research
            purposes only. It is not a clinical diagnostic tool.
            Consult a qualified radiologist for medical diagnosis.
        </p>
    </body>
    </html>
    """

    with open(html_path, "w", encoding="utf-8") as htmlfile:
        htmlfile.write(html_content)

    return render_template(
        "index.html",
        batch_results=batch_results,
        csv_filename=report_filename,
        html_filename=html_filename
    )


# DOWNLOAD CSV REPORT
@app.route("/download/<filename>")
def download_report(filename):
    if (
        os.path.basename(filename) != filename
        or not filename.endswith(".csv")
    ):
        return "Invalid report filename.", 400

    return send_from_directory(
        REPORT_FOLDER,
        filename,
        as_attachment=True
    )


# DOWNLOAD HTML REPORT
@app.route("/download_html/<filename>")
def download_html_report(filename):
    if (
        os.path.basename(filename) != filename
        or not filename.endswith(".html")
    ):
        return "Invalid HTML report filename.", 400

    return send_from_directory(
        REPORT_FOLDER,
        filename,
        as_attachment=True
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader=False
    )
