"""Heatmap sheets for right and wrong field photos, plus the most common mix-ups.

    python src/error_analysis.py    uses validation photos, so it can guide changes
"""
from collections import Counter

from PIL import Image, ImageDraw

from common import RESULTS, ROOT, get_split, open_image
from predictor import Detector, overlay


def sheet(items, path, cols=6):
    tile, text = 220, 44
    rows = (len(items) + cols - 1) // cols
    page = Image.new("RGB", (cols * tile, rows * (tile + text)), "white")
    draw = ImageDraw.Draw(page)
    for i, (photo, r, true) in enumerate(items):
        x, y = i % cols * tile, i // cols * (tile + text)
        page.paste(overlay(photo, r["cam"]).resize((tile - 6, tile - 6)), (x, y))
        draw.text((x + 2, y + tile - 4), f"true: {true}\nsaid: {r['label']} {r['confidence']:.0%}"
                  f"{'' if r['sure'] else ' (not sure)'}", fill="black")
    page.save(path, quality=88)


def main():
    det = Detector()
    right, wrong = [], []
    for row in get_split("plantdoc", "val").itertuples():
        photo = open_image(ROOT / row.path)
        r = det.predict(photo)
        (right if r["label"] == row.label else wrong).append((photo, r, row.label))
    for name, items in (("right", right), ("wrong", wrong)):
        items.sort(key=lambda t: -t[1]["confidence"])     # most confident first
        sheet(items[:18], RESULTS / f"heatmaps_{name}.jpg")
    pairs = Counter((t, r["label"]) for _, r, t in wrong)
    lines = [f"{n:3}  {t} -> {p}" for (t, p), n in pairs.most_common(12)]
    (RESULTS / "common_mixups.txt").write_text("count  true -> predicted\n" + "\n".join(lines) + "\n")
    print(f"{len(right)} right, {len(wrong)} wrong\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
