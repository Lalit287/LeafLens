"""Make lab photos look like field photos: new backgrounds, blur, light, shadow, cropping.

Run directly to build data/backgrounds.csv and a sample sheet in results/.
"""
import random
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from common import MEAN, NAMES, PLANTDOC, RESULTS, ROOT, STD, get_split

cv2.setNumThreads(0)      # the data loader already runs several workers
BACKGROUNDS = ROOT / "data/backgrounds.csv"
P_REPLACE = 0.7           # share of lab photos that get a new background

FIELD_AUG = A.Compose([
    A.RandomResizedCrop(size=(224, 224), scale=(0.45, 1.0), ratio=(0.75, 1.33)),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.2),
    A.Rotate(limit=30, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
    A.RandomShadow(num_shadows_limit=(1, 1), shadow_dimension=4, shadow_intensity_range=(0.2, 0.5), p=0.3),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.25, p=0.7),
    # Colour is a disease symptom, so hue moves only a little.
    A.HueSaturationValue(hue_shift_limit=6, sat_shift_limit=25, val_shift_limit=10, p=0.5),
    A.OneOf([A.MotionBlur(blur_limit=(3, 9)), A.GaussianBlur(blur_limit=(3, 7))], p=0.3),
    A.ImageCompression(quality_range=(40, 95), p=0.3),
], seed=42)


def read_small(path, size=512):
    """Fast RGB read for training: decode big JPEGs at reduced size."""
    with Image.open(path) as im:
        im.draft("RGB", (size, size))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((size, size))
        return np.array(im)


@lru_cache(maxsize=None)
def cutouts(folder):
    """Segmented files by photo name, with and without the random prefix some names carry."""
    full = {p.name.removesuffix("_final_masked.jpg"): p for p in folder.iterdir()}
    return {k.split("___")[-1]: p for k, p in full.items()} | full


def leaf_mask(photo_path, shape):
    """Leaf mask from PlantVillage's segmented copy, or None if it looks unusable."""
    folder = photo_path.parent
    files = cutouts(folder.parent.parent / "segmented" / folder.name)
    seg_path = files.get(photo_path.stem) or files.get(photo_path.stem.split("___")[-1])
    seg = cv2.imread(str(seg_path)) if seg_path else None
    if seg is None or seg.shape[:2] != shape:
        return None
    mask = (seg.max(2) > 25).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    mask = (labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    is_maize = folder.name.startswith("Corn")
    if mask.mean() < 0.12 or (mask.mean() > 0.95 and not is_maize):
        return None
    return mask


def leaf_strip(shape):
    """A gently curved band. Maize close-ups fill the frame, so there is no background to
    replace; showing a band of the leaf makes room for one. Used for every maize class,
    so that the shape does not give the class away."""
    h, w = shape
    y = np.arange(h)
    centre = w * (0.5 + random.uniform(-0.1, 0.1) * np.sin(np.pi * y / h))
    half = w * random.uniform(0.22, 0.42) * (1 + random.uniform(-0.25, 0.25) * (y / h - 0.5))
    x = np.arange(w)[None, :]
    return (np.abs(x - centre[:, None]) < half[:, None]).astype(np.uint8)


def replace_background(leaf, mask, bg):
    """Paste the leaf, randomly turned, scaled and shifted, on a random piece of bg."""
    h, w = leaf.shape[:2]
    side = random.randint(min(bg.shape[:2]) // 2, min(bg.shape[:2]))
    y, x = random.randint(0, bg.shape[0] - side), random.randint(0, bg.shape[1] - side)
    scene = cv2.resize(bg[y:y + side, x:x + side], (w, h), interpolation=cv2.INTER_AREA)
    if random.random() < 0.5:
        scene = cv2.GaussianBlur(scene, (0, 0), random.uniform(0.5, 3))   # out of focus
    m = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-180, 180), random.uniform(0.7, 1.15))
    m[:, 2] += random.uniform(-0.12, 0.12) * w, random.uniform(-0.12, 0.12) * h
    leaf = cv2.warpAffine(leaf, m, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    alpha = cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(np.float32)
    alpha = cv2.GaussianBlur(cv2.warpAffine(alpha, m, (w, h)), (0, 0), 1)[..., None]
    return (leaf * alpha + scene * (1 - alpha)).astype(np.uint8)


class FieldLeaves(Dataset):
    """Training images: lab photos with new backgrounds, and field photos as they are."""

    def __init__(self, frame):
        self.items = list(zip(frame.path, frame.label.map(NAMES.index), frame.source))
        self.backgrounds = pd.read_csv(BACKGROUNDS).path.tolist()

    def __len__(self):
        return len(self.items)

    def image(self, i):
        path, _, source = self.items[i]
        img = read_small(ROOT / path)
        if source == "plantvillage" and random.random() < P_REPLACE:
            mask = leaf_mask(ROOT / path, img.shape[:2])
            if mask is not None:
                if NAMES[self.items[i][1]].startswith("maize"):
                    mask = mask * leaf_strip(mask.shape)
                img = replace_background(img, mask, read_small(ROOT / random.choice(self.backgrounds)))
        return FIELD_AUG(image=img)["image"]

    def __getitem__(self, i):
        x = (self.image(i).astype(np.float32) / 255 - MEAN) / STD
        return torch.from_numpy(x.astype(np.float32).transpose(2, 0, 1)), self.items[i][1]


def main():
    from prepare_data import EXT, fingerprint, near_pairs
    # Backgrounds: PlantDoc training photos of crops outside this project. No labels are used.
    ours = ("tomato", "potato", "corn")
    paths = [str(p.relative_to(ROOT)) for d in sorted((PLANTDOC / "train").iterdir())
             if d.is_dir() and not d.name.lower().startswith(ours)
             for p in sorted(d.iterdir()) if p.suffix.lower() in EXT]
    held_out = pd.concat([get_split("plantdoc", s) for s in ("val", "test")]).path.tolist()
    with ProcessPoolExecutor() as pool:
        a = [(p, f[1]) for p, f in zip(paths, pool.map(fingerprint, paths, chunksize=16)) if f]
        b = [f[1] for f in pool.map(fingerprint, held_out, chunksize=16)]
        seen = {i for i, _ in near_pairs([h for _, h in a], b)}
        keep = [p for i, (p, _) in enumerate(a) if i not in seen]
        pd.DataFrame({"path": keep}).to_csv(BACKGROUNDS, index=False)
        print(f"{len(keep)} backgrounds kept, {len(seen)} matched held-out photos and were removed")

        lab = get_split("plantvillage", "train").sample(1500, random_state=1)
        ok = sum(pool.map(has_mask, lab.path, chunksize=64))
        print(f"usable leaf masks: {ok / len(lab):.1%}")
        by_class = lab.assign(ok=list(pool.map(has_mask, lab.path, chunksize=64))).groupby("label").ok.mean()
        print(by_class.round(2).to_string())

    random.seed(3)
    data = FieldLeaves(get_split("plantvillage", "train").groupby("label").sample(3, random_state=5))
    tiles = [data.image(i) for i in range(len(data))]
    sheet = np.vstack([np.hstack(tiles[r:r + 9]) for r in range(0, 45, 9)])
    Image.fromarray(sheet).resize((1350, 750)).save(RESULTS / "augmentation_samples.jpg")


def has_mask(path):
    return leaf_mask(ROOT / path, read_small(ROOT / path).shape[:2]) is not None


if __name__ == "__main__":
    main()
