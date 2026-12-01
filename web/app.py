"""Presentation demo for the trained digit CNN."""

import base64
import binascii
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image, ImageOps, UnidentifiedImageError


ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
MODEL_PATH = ROOT / "digit_cnn.keras"
MAX_IMAGE_BYTES = 2_000_000

app = FastAPI(title="Digit Lab", docs_url=None, redoc_url=None)


class PredictionRequest(BaseModel):
    image: str


def prepare_image(data_url: str) -> np.ndarray:
    if not data_url.startswith("data:image/png;base64,"):
        raise ValueError("Send a PNG drawing from the canvas.")
    encoded = data_url.split(",", 1)[1]
    if len(encoded) > MAX_IMAGE_BYTES * 4 // 3 + 8:
        raise ValueError("The image is too large.")
    try:
        data = base64.b64decode(encoded, validate=True)
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError("The image is too large.")
        with Image.open(BytesIO(data)) as source:
            if source.width > 1024 or source.height > 1024:
                raise ValueError("The drawing dimensions are too large.")
            image = source.convert("L")
    except (binascii.Error, UnidentifiedImageError, OSError) as exc:
        raise ValueError("The image could not be read.") from exc

    # Canvas pixels are black with light strokes, like the dataset.
    image = ImageOps.autocontrast(image)
    pixels = np.asarray(image)
    mask = pixels > 22
    if not mask.any():
        raise ValueError("Draw a digit before predicting.")
    rows, cols = np.where(mask)
    crop = image.crop((int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1))
    ratio = 20 / max(crop.size)
    width = max(1, round(crop.width * ratio))
    height = max(1, round(crop.height * ratio))
    crop = crop.resize((width, height), Image.Resampling.LANCZOS)
    centered = Image.new("L", (28, 28), 0)
    centered.paste(crop, ((28 - width) // 2, (28 - height) // 2))
    return np.asarray(centered, dtype=np.float32).reshape(1, 28, 28, 1) / 255.0


@lru_cache(maxsize=1)
def get_model():
    from tensorflow import keras

    return keras.models.load_model(MODEL_PATH)


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/styles.css")
def styles():
    return FileResponse(STATIC / "styles.css", media_type="text/css")


@app.get("/script.js")
def script():
    return FileResponse(STATIC / "script.js", media_type="text/javascript")


@app.get("/confusion_matrix.png")
def confusion_matrix():
    return FileResponse(ROOT / "confusion_matrix.png", media_type="image/png")


@app.post("/api/predict")
def predict(payload: PredictionRequest):
    try:
        image = prepare_image(payload.image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        scores = get_model().predict(image, verbose=0)[0]
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Model unavailable. Check the server logs.") from exc
    return {"digit": int(np.argmax(scores)), "scores": [round(float(score), 5) for score in scores]}
