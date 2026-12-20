# Deep Learning-Based Brain Tumor Classification from MRI Images

**Internship Task:** AI-DL-001  
**Student:** Rohit Tekale  
**Student Code:** DAS017395  
**Domain:** AI & Deep Learning

## Project Overview

This project uses deep learning to classify brain MRI images into four categories:

- Glioma
- Meningioma
- No Tumor
- Pituitary

The project uses a baseline CNN and transfer learning with ResNet50.

## Technologies Used

- Python
- TensorFlow and Keras
- NumPy and Pandas
- Scikit-learn
- OpenCV
- Matplotlib
- Flask
- Google Colab

## Dataset

[Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

- Total images used: 7,200
- Training: 5,040
- Validation: 1,080
- Testing: 1,080
- Classes: 4

## Model Performance

| Model | Test Accuracy |
|---|---:|
| Baseline CNN | 76.94% |
| ResNet50 | 96.30% |

**Final ResNet50 Macro F1-score: 96.29%**

## Features

- MRI image preprocessing
- Data augmentation
- CNN model training
- ResNet50 transfer learning and fine-tuning
- Confusion matrix and classification report
- Grad-CAM visualization
- Flask web application
- Batch image prediction
- Downloadable HTML prediction report

## Trained Model

Download the trained ResNet50 model:

[Download resnet50_best_newsplit.keras](https://drive.google.com/file/d/14wKaTtqXch0_0CMf6XkuCFJN09yLBQDM/view?usp=sharing)

**Download Label Encoder:** [label_encoder.pkl](https://drive.google.com/file/d/1dQbYGjDrpLFnCihMUChuDVI3GBh4dyyZ/view?usp=drive_link)

The Google Drive file must be accessible to reviewers.

## Installation

```bash
pip install -r requirements.txt
```

## Running the Flask Application

```bash
python app.py
```

## Repository Contents

- `Flask_App/` – Flask application source code
- `Results/` – Evaluation results and visualizations
- `Report/` – Final internship report
- `requirements.txt` – Python dependencies

## Disclaimer

This project is developed for educational purposes only. It is not a certified medical diagnostic system and must not be used as a substitute for professional medical advice.

## Author

**Rohit Tekale**  
GitHub: https://github.com/rohitxai999
