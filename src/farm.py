"""Five extra plants from Mendeley Data. Each comes from its own photo collection.

There is no independent test set for these plants: training and test photos come from the
same collection, so scores on them are likely better than real use.
"""
import re
from pathlib import Path

import cv2
import numpy as np

_BANANA = ("banana/x/Banana Leaf Spot Diseases (BananaLSD) Dataset for Classification of Banana Leaf "
           "Diseases Using Machine Learning/BananaLSD/OriginalSet")     # not the pre-augmented copies
_COTTON, _MANGO = "cotton/x/Original Dataset", "mango/x/MangoLeafBD Dataset"
_RICE, _CANE = "rice/x/Original Images", "sugarcane/x/Sugarcane Leaf Disease Dataset"

# our name: folder inside data/extra
FARM_CLASSES = {
    "banana_healthy": f"{_BANANA}/healthy",
    "banana_cordana": f"{_BANANA}/cordana",
    "banana_pestalotiopsis": f"{_BANANA}/pestalotiopsis",
    "banana_sigatoka": f"{_BANANA}/sigatoka",
    "cotton_healthy": f"{_COTTON}/Healthy Leaf",
    "cotton_bacterial_blight": f"{_COTTON}/Bacterial Blight",
    "cotton_curl_virus": f"{_COTTON}/Curl Virus",
    "cotton_herbicide_damage": f"{_COTTON}/Herbicide Growth Damage",
    "cotton_leafhopper_damage": f"{_COTTON}/Leaf Hopper Jassids",
    "cotton_leaf_reddening": f"{_COTTON}/Leaf Redding",
    "cotton_leaf_variegation": f"{_COTTON}/Leaf Variegation",
    "mango_healthy": f"{_MANGO}/Healthy",
    "mango_anthracnose": f"{_MANGO}/Anthracnose",
    "mango_bacterial_canker": f"{_MANGO}/Bacterial Canker",
    "mango_cutting_weevil": f"{_MANGO}/Cutting Weevil",
    "mango_die_back": f"{_MANGO}/Die Back",
    "mango_gall_midge": f"{_MANGO}/Gall Midge",
    "mango_powdery_mildew": f"{_MANGO}/Powdery Mildew",
    "mango_sooty_mould": f"{_MANGO}/Sooty Mould",
    "rice_healthy": f"{_RICE}/Healthy Leaf",
    "rice_bacterial_blight": f"{_RICE}/Bacterial Leaf Blight",
    "rice_brown_spot": f"{_RICE}/Brown Spot",
    "rice_tungro_virus": f"{_RICE}/Tungro Virus",
    "sugarcane_healthy": f"{_CANE}/Healthy",
    "sugarcane_mosaic": f"{_CANE}/Mosaic",
    "sugarcane_red_rot": f"{_CANE}/RedRot",
    "sugarcane_rust": f"{_CANE}/Rust",
    "sugarcane_yellow_disease": f"{_CANE}/Yellow",
}
BLOCK = 10      # neighbouring photos, by number or time taken, that stay in one split


def shot_order(path):
    """Numbers in the file name. For phone photos these are the date and time."""
    return [int(n) for n in re.findall(r"\d+", Path(path).stem)][:3]


def turned_views(image):
    """The photo in all 8 rotations and mirrorings, tiny and standardised for comparison.

    Returns two versions: overall look, and fine detail only. Plain striped leaves share
    an overall look, so copies must match on both.
    """
    small = np.asarray(image.resize((48, 48), 3), dtype=np.float32)
    return standard_views(small), standard_views(small - cv2.GaussianBlur(small, (0, 0), 3))


def standard_views(small):
    views = [np.rot90(small, k) for k in range(4)]
    views += [v[:, ::-1] for v in views]
    flat = np.stack([v.reshape(-1) for v in views])
    flat -= flat.mean(1, keepdims=True)
    return flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-6)


def without_copies(views, alike=0.985, detail=0.85):
    """Indices to keep: one photo from each set of copies, even if turned or mirrored."""
    look, fine = (np.stack(v) for v in zip(*views))
    same = np.zeros((len(views), len(views)), bool)
    for v in range(8):
        same |= (look[:, 0] @ look[:, v].T >= alike) & (fine[:, 0] @ fine[:, v].T >= detail)
    keep = []
    for i in range(len(views)):
        if not same[i, keep].any():
            keep.append(i)
    return keep


def group_photos(paths):
    """Group id per photo of one class: photos numbered or taken close together."""
    order = sorted(range(len(paths)), key=lambda i: shot_order(paths[i]))
    parent = list(range(len(paths)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_at = {}
    for rank, i in enumerate(order):
        parent[root(i)] = root(order[rank - rank % BLOCK])
        same_shot = tuple(shot_order(paths[i])[:2])
        parent[root(i)] = root(first_at.setdefault(same_shot, i))
    return [root(i) for i in range(len(paths))]


def plain_background_mask(img):
    """Leaf mask for photos taken on plain pale paper, or None for any other photo."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, w = hsv.shape[:2]
    e = max(4, min(h, w) // 20)
    corners = [hsv[:e, :e], hsv[:e, -e:], hsv[-e:, :e], hsv[-e:, -e:]]
    def pale_colour(c):        # white or grey paper, or white paper photographed with a blue tint
        hue, sat = np.median(c[..., 0]), np.median(c[..., 1])
        return sat < 70 or (90 < hue < 130 and sat < 150)

    pale = [c for c in corners if pale_colour(c) and np.median(c[..., 2]) > 90 and c[..., 2].std() < 14]
    if len(pale) < 3:
        return None
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref = np.median(np.concatenate([c.reshape(-1, 3) for c in
                                    (lab[:e, :e], lab[:e, -e:], lab[-e:, :e], lab[-e:, -e:])]), 0)
    diff = np.sqrt(((lab - ref) ** 2 * (0.4, 1.5, 1.5)).sum(2))
    diff = cv2.GaussianBlur(np.clip(diff, 0, 255).astype(np.uint8), (5, 5), 0)
    _, mask = cv2.threshold(diff, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    mask = (labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    return mask if 0.04 < mask.mean() < 0.9 else None
