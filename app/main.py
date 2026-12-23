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
from common import CLASSES, SINGLE_CONDITION  # noqa: E402
from predictor import Detector, overlay  # noqa: E402

# When unsure, guesses are shown only if one plant holds this much of the confidence.
# On validation photos this shows them for 89% of unsure leaf photos (plant right in 75%)
# and for 24% of unsure non-leaf photos.
GUESS_SUPPORT = 0.4
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 60_000_000
app = FastAPI(title="LeafLens")
detector = Detector()


PLANT_NAMES = {"pepper": "Bell pepper"}


def pretty(label):
    crop, condition = label.split("_", 1)
    return {"crop": PLANT_NAMES.get(crop, crop.capitalize()), "condition": condition.replace("_", " ")}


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


@app.get("/plants")
def plants():
    """What the loaded model knows, for the list on the page."""
    known = {}
    for name in detector.names:
        p = pretty(name)
        known.setdefault(p["crop"], []).append(p["condition"])
    return [{"plant": k, "conditions": sorted(v, key=lambda c: (c != "healthy", c))} for k, v in sorted(known.items())]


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
        if r["plant_support"] < GUESS_SUPPORT:
            return {"sure": False, "guesses": []}
        return {"sure": False, "plant": pretty(r["plant"] + "_")["crop"],
                "guesses": [{**pretty(t["label"]), "confidence": round(t["confidence"], 3)}
                            for t in r["top3"] if t["confidence"] >= 0.05]}
    buf = io.BytesIO()
    overlay(photo, r["cam"]).save(buf, "JPEG", quality=85)
    return {"sure": True, **pretty(r["label"]), "confidence": round(r["confidence"], 3),
            # Only one condition was taught for this plant, so naming it is not a health check.
            "plant_only": r["label"].split("_")[0] in SINGLE_CONDITION,
            # No field photos of this condition were available to test on.
            "lab_only": CLASSES[r["label"]][1] is None,
            "others": [{**pretty(t["label"]), "confidence": round(t["confidence"], 3)} for t in r["top3"][1:]],
            "heatmap": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}
