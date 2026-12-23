"""Things every script shares: paths, the class list, image transforms, the dataset."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from farm import FARM_CLASSES

ROOT = Path(__file__).resolve().parent.parent
PLANTVILLAGE = ROOT / "data/plantvillage/raw/color"
PLANTDOC = ROOT / "data/plantdoc"
FARM = ROOT / "data/extra"
LEAF_MAP = ROOT / "data/plantvillage/leaf_grouping/leaf-map.json"
SPLITS = ROOT / "data/splits.csv"
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"

# our name: (PlantVillage folder, PlantDoc folder or None if PlantDoc has no such class)
CLASSES = {
    "tomato_healthy": ("Tomato___healthy", "Tomato leaf"),
    "tomato_early_blight": ("Tomato___Early_blight", "Tomato Early blight leaf"),
    "tomato_late_blight": ("Tomato___Late_blight", "Tomato leaf late blight"),
    "tomato_bacterial_spot": ("Tomato___Bacterial_spot", "Tomato leaf bacterial spot"),
    "tomato_septoria": ("Tomato___Septoria_leaf_spot", "Tomato Septoria leaf spot"),
    "tomato_leaf_mold": ("Tomato___Leaf_Mold", "Tomato mold leaf"),
    "tomato_mosaic_virus": ("Tomato___Tomato_mosaic_virus", "Tomato leaf mosaic virus"),
    "tomato_yellow_curl": ("Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato leaf yellow virus"),
    "potato_early_blight": ("Potato___Early_blight", "Potato leaf early blight"),
    "potato_late_blight": ("Potato___Late_blight", "Potato leaf late blight"),
    "potato_healthy": ("Potato___healthy", None),
    "maize_grey_leaf_spot": ("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn Gray leaf spot"),
    "maize_leaf_blight": ("Corn_(maize)___Northern_Leaf_Blight", "Corn leaf blight"),
    "maize_rust": ("Corn_(maize)___Common_rust_", "Corn rust leaf"),
    "maize_healthy": ("Corn_(maize)___healthy", None),
    "tomato_target_spot": ("Tomato___Target_Spot", None),
    "tomato_spider_mites": ("Tomato___Spider_mites Two-spotted_spider_mite", None),  # PlantDoc has only 2 photos
    "apple_healthy": ("Apple___healthy", "Apple leaf"),
    "apple_scab": ("Apple___Apple_scab", "Apple Scab Leaf"),
    "apple_black_rot": ("Apple___Black_rot", None),
    "apple_cedar_rust": ("Apple___Cedar_apple_rust", "Apple rust leaf"),
    "grape_healthy": ("Grape___healthy", "grape leaf"),
    "grape_black_rot": ("Grape___Black_rot", "grape leaf black rot"),
    "grape_black_measles": ("Grape___Esca_(Black_Measles)", None),
    "grape_leaf_blight": ("Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", None),
    "pepper_healthy": ("Pepper,_bell___healthy", "Bell_pepper leaf"),
    "pepper_bacterial_spot": ("Pepper,_bell___Bacterial_spot", "Bell_pepper leaf spot"),
    "cherry_healthy": ("Cherry_(including_sour)___healthy", "Cherry leaf"),
    "cherry_powdery_mildew": ("Cherry_(including_sour)___Powdery_mildew", None),
    "peach_healthy": ("Peach___healthy", "Peach leaf"),
    "peach_bacterial_spot": ("Peach___Bacterial_spot", None),
    "strawberry_healthy": ("Strawberry___healthy", "Strawberry leaf"),
    "strawberry_leaf_scorch": ("Strawberry___Leaf_scorch", None),
    # Plants with a single condition: the model can name the plant, but not judge its health.
    "blueberry_healthy": ("Blueberry___healthy", "Blueberry leaf"),
    "raspberry_healthy": ("Raspberry___healthy", "Raspberry leaf"),
    "soybean_healthy": ("Soybean___healthy", "Soyabean leaf"),
    "squash_powdery_mildew": ("Squash___Powdery_mildew", "Squash Powdery mildew leaf"),
    "orange_citrus_greening": ("Orange___Haunglongbing_(Citrus_greening)", None),
}
# The headline score uses only classes present in both datasets.
# Extra plants, in neither dataset above. See farm.py.
CLASSES |= {name: (None, None) for name in FARM_CLASSES}
NAMES = list(CLASSES)
CROPS = [n.split("_")[0] for n in NAMES]
SINGLE_CONDITION = {c for c in CROPS if CROPS.count(c) == 1}
SHARED = [i for i, n in enumerate(NAMES) if CLASSES[n][1]]

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TRAIN_TF = T.Compose([
    T.RandomResizedCrop(224, scale=(0.7, 1.0)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])
# No randomness here, so scores are repeatable.
EVAL_TF = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def open_image(path):
    """Open as RGB, honouring the rotation flag that phones store in the photo."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


class Leaves(Dataset):
    def __init__(self, frame, tf):
        self.items = [(ROOT / p, NAMES.index(l)) for p, l in zip(frame.path, frame.label)]
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        return self.tf(open_image(path)), y


def get_split(source, split):
    df = pd.read_csv(SPLITS)
    return df[(df.source == source) & (df.split == split)].reset_index(drop=True)


def make_loader(frame, tf, batch=64, shuffle=False, workers=6):
    return DataLoader(Leaves(frame, tf), batch_size=batch, shuffle=shuffle,
                      num_workers=workers, persistent_workers=workers > 0)
