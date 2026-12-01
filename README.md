# Handwritten Digit Recognizer

A Python notebook that trains a convolutional neural network (CNN) to classify grayscale images of handwritten digits from 0 to 9. It uses the [Kaggle Digit Recognizer dataset](https://www.kaggle.com/competitions/digit-recognizer/data): each image is supplied as 784 pixel values and reshaped to 28 × 28 × 1.

## Results

The recorded notebook run reached **99.02% accuracy on a held-out validation split** of 4,200 labeled images after eight epochs (validation loss: 0.0344). This is the result of one saved run, not a measured score for the unlabeled `test.csv` or for arbitrary handwriting. See the [confusion matrix](confusion_matrix.png) for per-digit errors.

## Run locally

### Interactive demo

The `web/` app lets visitors draw one digit and see the saved CNN's prediction and ten class scores. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r web-requirements.txt
uvicorn web.app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. On Windows, activate the environment with `.venv\Scripts\activate`. The server needs `digit_cnn.keras` and `confusion_matrix.png` in the repository root. The first prediction can take longer while TensorFlow loads the model. A browser needs to reach the Python server; opening `index.html` directly will not run inference. The model works best with a single large, light digit on the dark canvas; hand-drawn input can differ from the training data.

### Retrain in the notebook

1. Install Python 3.10 or later and download `train.csv` and `test.csv` from [the dataset page](https://www.kaggle.com/competitions/digit-recognizer/data). Kaggle may require an account. Put both files beside the notebook. These large input datasets are not included in the repository.
2. Create an environment and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   jupyter lab
   ```

   On Windows, activate with `.venv\Scripts\activate` instead.
3. Open `Handwritten_Digit_Recognizer.ipynb` and run the cells from top to bottom. The first cell trains and saves the model and predictions; the second evaluates the validation set and saves the plots. A CPU works, though training may take longer than the recorded GPU run. TensorFlow results can differ across hardware and versions.

The first cell produces `digit_cnn.keras` and `submission.csv`. The CSV has `ImageId` and `Label` columns, with one prediction per row in `test.csv`. The second cell produces `confusion_matrix.png` and `test_predictions.png`.

## Method

- Normalize pixel values from 0–255 to 0–1 and reshape each 784-value row to 28 × 28 × 1.
- Split the 42,000 labeled rows into 37,800 training and 4,200 validation rows with a stratified split (`random_state=42`). The 28,000 unlabeled test rows are used only to create predictions.
- Train two convolution and pooling blocks with 32 and 64 filters, then a 128-unit dense layer with 0.3 dropout and a 10-class softmax output. The loss is sparse categorical cross-entropy, optimized with Adam.
- Report validation accuracy and a per-class precision/recall/F1 report. The ten pictured test predictions are visual examples without ground-truth labels.

## Files

| File | Purpose |
| --- | --- |
| `Handwritten_Digit_Recognizer.ipynb` | Training, validation, plots, and submission generation |
| `digit_cnn.keras` | Model saved by the recorded run |
| `submission.csv` | Predictions for the unlabeled test set |
| `confusion_matrix.png` | Validation confusion matrix |
| `test_predictions.png` | Sample unlabeled test images and predicted digits |

The notebook uses relative paths, so run it from the directory containing the two downloaded CSV files.

