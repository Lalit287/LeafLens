"""The finished detector: photo in, diagnosis or "not sure" out. Used by the web app."""
import timm
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

from common import EVAL_TF, ROOT

MODEL_FILE = ROOT / "models/detector.pt"


class Detector:
    def __init__(self, path=MODEL_FILE, dev="cpu"):
        ck = torch.load(path, map_location=dev)
        self.names, self.temperature, self.threshold = ck["names"], ck["temperature"], ck["threshold"]
        self.dev = dev
        self.model = timm.create_model("efficientnet_b0", num_classes=len(self.names)).to(dev).eval()
        self.model.load_state_dict(ck["model"])

    def _run(self, image):
        """Probabilities, plus Grad-CAM: where in the photo the top class found support."""
        x = EVAL_TF(image).unsqueeze(0).to(self.dev)
        feats = self.model.forward_features(x).detach().requires_grad_(True)
        logits = self.model.forward_head(feats)[0]
        top = logits.argmax()
        grad, = torch.autograd.grad(logits[top], feats)
        cam = (grad.mean((2, 3), keepdim=True) * feats).sum(1, keepdim=True).relu()
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        cam = (cam / cam.max().clamp(min=1e-8)).detach().cpu().numpy()
        return (logits / self.temperature).softmax(0).detach().cpu().numpy(), cam

    def predict(self, image):
        probs, cam = self._run(image)
        order = probs.argsort()[::-1][:3]
        plants = {}
        for name, p in zip(self.names, probs):
            plant = name.split("_")[0]
            plants[plant] = plants.get(plant, 0.0) + float(p)
        plant = max(plants, key=plants.get)
        return {
            "sure": bool(probs[order[0]] >= self.threshold),
            "label": self.names[order[0]],
            "confidence": float(probs[order[0]]),
            "top3": [{"label": self.names[i], "confidence": float(probs[i])} for i in order],
            "plant": plant,
            "plant_support": plants[plant],     # confidence summed over all its conditions
            "cam": cam,
        }


def overlay(image, cam):
    """Heatmap drawn over exactly the part of the photo the model saw."""
    w, h = image.size
    s = 256 / min(w, h)
    view = image.resize((max(256, round(w * s)), max(256, round(h * s))))
    left, top = (view.width - 224) // 2, (view.height - 224) // 2
    view = np.asarray(view.crop((left, top, left + 224, top + 224)), dtype=np.float32)
    # dark -> orange -> yellow as support grows
    heat = np.stack([np.clip(cam * 2, 0, 1), np.clip(cam * 1.6 - 0.4, 0, 1), np.clip(cam * 2 - 1.7, 0, 1)], -1)
    alpha = (0.65 * cam)[..., None]
    return Image.fromarray((view * (1 - alpha) + 255 * heat * alpha).astype(np.uint8)).resize((448, 448))
