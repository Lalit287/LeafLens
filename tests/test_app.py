"""Run with: python -m pytest tests"""
import io
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import main  # noqa: E402

client = TestClient(main.app)


def jpeg(size=(300, 400), exif=None):
    buf = io.BytesIO()
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (*size[::-1], 3), dtype=np.uint8))
    im.save(buf, "JPEG", **({"exif": exif} if exif else {}))
    return buf.getvalue()


def post(data, name="x.jpg"):
    return client.post("/predict", files={"file": (name, data)})


def test_page_and_health():
    page = client.get("/")
    assert "LeafLens" in page.text
    assert page.headers["cache-control"] == "no-cache"
    assert client.get("/health").json() == {"ok": True}


def test_plant_list_matches_the_model():
    plants = client.get("/plants").json()
    assert sum(len(p["conditions"]) for p in plants) == len(main.detector.names)


def test_confident_answer_has_heatmap(monkeypatch):
    monkeypatch.setattr(main.detector, "threshold", 0.0)
    r = post(jpeg()).json()
    assert r["sure"] and r["crop"] in {main.pretty(n)["crop"] for n in main.CLASSES}
    assert r["heatmap"].startswith("data:image/jpeg;base64,") and len(r["others"]) == 2


def test_doubtful_answer_shows_marked_guesses(monkeypatch):
    monkeypatch.setattr(main.detector, "threshold", 1.01)
    monkeypatch.setattr(main, "GUESS_SUPPORT", 0.0)
    r = post(jpeg()).json()
    assert r["sure"] is False and r["plant"] and len(r["guesses"]) <= 3
    assert "condition" not in r and "heatmap" not in r


def test_no_guesses_without_support_for_one_plant(monkeypatch):
    monkeypatch.setattr(main.detector, "threshold", 1.01)
    monkeypatch.setattr(main, "GUESS_SUPPORT", 1.01)
    assert post(jpeg()).json() == {"sure": False, "guesses": []}


def test_single_condition_plants_are_flagged(monkeypatch):
    monkeypatch.setattr(main.detector, "threshold", 0.0)
    real = main.detector.predict
    for label, plant_only, lab_only in (("orange_citrus_greening", True, True), ("soybean_healthy", True, False),
                                        ("apple_scab", False, False), ("grape_black_measles", False, True)):
        monkeypatch.setattr(main.detector, "predict", lambda im, l=label: {**real(im), "label": l})
        r = post(jpeg()).json()
        assert (r["plant_only"], r["lab_only"]) == (plant_only, lab_only)


def test_bad_uploads():
    assert post(b"not a photo").status_code == 415
    assert post(b"").status_code == 415
    assert post(b"0" * (main.MAX_BYTES + 1)).status_code == 413


def test_phone_rotation_is_applied():
    exif = Image.Exif()
    exif[0x0112] = 6
    assert main.read_photo(jpeg((300, 400), exif.tobytes())).size == (400, 300)


def test_narrow_photo(monkeypatch):
    monkeypatch.setattr(main.detector, "threshold", 0.0)
    assert post(jpeg((2000, 60))).status_code == 200
