# Handwritten Digit Recognizer

A machine learning project built in Python that classifies handwritten digits (`0`–`9`) from `28x28` grayscale images using a Convolutional Neural Network (CNN).

## Overview
- **Goal:** Accurately recognize handwritten digits from pixel intensity data and generate predictions on unseen test images.
- **Approach:** Preprocessed flat 784-pixel rows into normalized `28x28x1` image arrays and trained a CNN using TensorFlow/Keras in Google Colab.
- **Validation Accuracy:** **99.02%** (`0.0344` validation loss) after 8 epochs.

## Dataset
- **`train.csv`:** 42,000 labeled images (`label` column `0–9` + `pixel0` through `pixel783`). Split 90/10 using stratified sampling into 37,800 training samples and 4,200 validation samples.
- **`test.csv`:** 28,000 unlabeled images (`pixel0` through `pixel783`) used to generate final predictions.
- https://drive.google.com/drive/folders/17y_eUWcyR2LfK0ILBbxNu3ElgAGX599Y?usp=sharing


## Model Architecture
1. **Input:** `28x28x1` normalized grayscale image (`0.0` to `1.0`)
2. **Conv2D (32 filters, 3x3, ReLU)** + **MaxPooling2D (2x2)**
3. **Conv2D (64 filters, 3x3, ReLU)** + **MaxPooling2D (2x2)**
4. **Flatten** + **Dropout (0.3)**
5. **Dense (128 units, ReLU)**
6. **Output Dense (10 units, Softmax)**

## Repository Contents
- `Handwritten_Digit_Recognizer.ipynb` — Google Colab notebook containing data loading, preprocessing, CNN training, evaluation, and visualization.
- `digit_cnn.keras` — Saved trained Keras CNN model.
- `submission.csv` — Predicted digit labels for all 28,000 rows in `test.csv`.
- `confusion_matrix.png` — Validation set confusion matrix across classes `0–9`.
- `test_predictions.png` — Visual sample of predicted labels on `test.csv` images.

## Tech Stack
- Python 3
- TensorFlow / Keras
- NumPy & Pandas
- Scikit-learn
- Matplotlib

