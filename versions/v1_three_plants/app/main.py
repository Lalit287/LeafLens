"""Web service: serves the page and answers POST /predict.

    uvicorn app.main:app --port 8000
"""
import base64
import io
import sys
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from predictor import Detector, overlay  # noqa: E402

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 60_000_000
app = FastAPI(title="Leaf disease detector")
detector = Detector()


def pretty(label):
    crop, condition = label.split("_", 1)
    return {"crop": crop.capitalize(), "condition": condition.replace("_", " ")}


def read_photo(data):
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.width * im.height > MAX_PIXELS:
                raise HTTPException(413, "That photo has too many pixels. Try a smaller one.")
            return ImageOps.exif_transpose(im).convert("RGB")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(415, "That file could not be read as a photo. Use JPEG, PNG or WebP.")


@app.get("/")
def page():
    # Browsers must check for a newer page instead of reusing a stored one.
    return FileResponse(HERE / "static/index.html", headers={"Cache-Control": "no-cache"})


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "That photo is over 12 MB. Try a smaller one.")
    photo = read_photo(data)
    r = detector.predict(photo)
    if not r["sure"]:
        return {"sure": False}      # no guess is sent, so none can be shown by mistake
    buf = io.BytesIO()
    overlay(photo, r["cam"]).save(buf, "JPEG", quality=85)
    return {"sure": True, **pretty(r["label"]), "confidence": round(r["confidence"], 3),
            "others": [{**pretty(t["label"]), "confidence": round(t["confidence"], 3)} for t in r["top3"][1:]],
            "heatmap": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}
