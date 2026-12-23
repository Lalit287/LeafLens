"""Make confidence honest, choose when to say "not sure", and export the final model.

    python src/calibrate.py --name mixed            choose, using validation photos only
    python src/calibrate.py --name mixed --final    also score the test split, once, at the end
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn.functional as F

from common import CHECKPOINTS, EVAL_TF, NAMES, RESULTS, device, get_split, make_loader
from predictor import MODEL_FILE

TARGET = 0.85        # wanted accuracy on the photos the app agrees to answer
MIN_ACCEPTED = 30    # do not trust an accuracy measured on fewer photos than this


@torch.no_grad()
def get_logits(model, frame, dev):
    out = [(model(x.to(dev)).cpu(), y) for x, y in make_loader(frame, EVAL_TF, workers=4)]
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


def fit_temperature(logits, y):
    grid = torch.logspace(-1, 1.3, 400)
    return float(grid[torch.stack([F.cross_entropy(logits / t, y) for t in grid]).argmin()])


def calibration_error(conf, right, bins=10):
    """Average distance between stated confidence and actual accuracy."""
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum((which == b).mean() * abs(conf[which == b].mean() - right[which == b].mean())
                     for b in range(bins) if (which == b).any()))


def curve(conf, right):
    """Accuracy on accepted photos and share accepted, at every possible threshold."""
    order = np.argsort(-conf)
    n = np.arange(1, len(conf) + 1)
    return conf[order], np.cumsum(right[order]) / n, n / len(conf)


def pick_threshold(conf, right):
    t, acc, share = curve(conf, right)
    ok = np.flatnonzero((np.arange(1, len(t) + 1) >= MIN_ACCEPTED) & (acc >= TARGET))
    if len(ok):
        return float(t[ok[-1]]), True      # answers as many photos as possible at the target
    best = MIN_ACCEPTED - 1 + int(acc[MIN_ACCEPTED - 1:].argmax())
    return float(t[best]), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    dev = device()
    ck = torch.load(CHECKPOINTS / f"{a.name}_last.pt", map_location=dev)
    model = timm.create_model("efficientnet_b0", num_classes=len(NAMES)).to(dev).eval()
    model.load_state_dict(ck["model"])

    val_logits, val_y = get_logits(model, get_split("plantdoc", "val"), dev)
    temp = fit_temperature(val_logits, val_y)
    conf, pred = (val_logits / temp).softmax(1).max(1)
    threshold, reached = pick_threshold(conf.numpy(), (pred == val_y).numpy())
    result = {"model": a.name, "temperature": temp, "threshold": threshold,
              "target_accuracy": TARGET, "target_reached_on_validation": reached}

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for split in ("val", "test") if a.final else ("val",):
        logits, y = (val_logits, val_y) if split == "val" else get_logits(model, get_split("plantdoc", split), dev)
        raw = logits.softmax(1).max(1).values.numpy()
        conf, pred = (t.numpy() for t in (logits / temp).softmax(1).max(1))
        right = pred == y.numpy()
        take = conf >= threshold
        result[split] = {
            "photos": len(y), "accuracy_all": float(right.mean()),
            "accepted": int(take.sum()), "share_rejected": float(1 - take.mean()),
            "accuracy_accepted": float(right[take].mean()) if take.any() else None,
            "calibration_error_before": calibration_error(raw, right),
            "calibration_error_after": calibration_error(conf, right),
        }
        _, acc, share = curve(conf, right)
        ax.plot(1 - share, acc, label=f"PlantDoc {split} ({len(y)} photos)")
        ax.scatter(1 - take.mean(), right[take].mean() if take.any() else 0, zorder=3)
    ax.set(xlabel="Share of photos rejected as 'not sure'", ylabel="Accuracy on accepted photos",
           ylim=(0, 1.02), title="Dots mark the chosen threshold")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(RESULTS / "rejection_curve.png", dpi=130)

    MODEL_FILE.parent.mkdir(exist_ok=True)
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "names": NAMES,
                "temperature": temp, "threshold": threshold}, MODEL_FILE)
    (RESULTS / "calibration.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
