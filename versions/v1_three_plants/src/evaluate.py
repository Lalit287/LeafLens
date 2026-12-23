"""Score a trained model on both datasets and measure the gap.

    python src/evaluate.py --split val     while making choices
    python src/evaluate.py --split test    only for final numbers

All models are scored after their last epoch, so none gets an advantage from
picking its luckiest checkpoint.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from common import CHECKPOINTS, EVAL_TF, NAMES, RESULTS, SHARED, device, get_split, make_loader
from train import predict


def macro_f1(ys, ps):
    """Every shared class counts equally, however many photos it has."""
    return f1_score(ys, ps, labels=SHARED, average="macro", zero_division=0)


def interval(ys, ps, rounds=1000):
    """95% bootstrap interval: re-draw the photos of each class and re-score."""
    rng = np.random.default_rng(42)
    by_class = [np.flatnonzero(ys == c) for c in np.unique(ys)]
    scores = []
    for _ in range(rounds):
        i = np.concatenate([rng.choice(b, len(b)) for b in by_class])
        scores.append(macro_f1(ys[i], ps[i]))
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]


def plot_confusion(ys, ps, title, path):
    cm = confusion_matrix(ys, ps, labels=range(len(NAMES)))[SHARED]
    share = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for r, c in zip(*np.nonzero(cm)):
        ax.text(c, r, cm[r, c], ha="center", va="center", fontsize=8,
                color="white" if share[r, c] > 0.5 else "black")
    ax.set_xticks(range(len(NAMES)), NAMES, rotation=60, ha="right")
    ax.set_yticks(range(len(SHARED)), [NAMES[i] for i in SHARED])
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--checkpoint", choices=["last", "best"], default="last")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    a = ap.parse_args()

    dev = device()
    ck = torch.load(CHECKPOINTS / f"{a.name}_{a.checkpoint}.pt", map_location=dev)
    assert ck.get("names", NAMES) == NAMES, "checkpoint was trained with a different class list"
    model = timm.create_model("efficientnet_b0", num_classes=len(NAMES)).to(dev)
    model.load_state_dict(ck["model"])

    summary = {"checkpoint": a.checkpoint, "checkpoint_epoch": ck["epoch"], "split": a.split}
    for source in ("plantvillage", "plantdoc"):
        frame = get_split(source, a.split)
        # Shared classes only, so both datasets are scored on the same task.
        frame = frame[frame.label.isin([NAMES[i] for i in SHARED])].reset_index(drop=True)
        ys, probs = predict(model, make_loader(frame, EVAL_TF, workers=4), dev)
        ps = probs.argmax(1)
        tag = f"{a.name}_{source}_{a.split}"

        out = frame[["path", "label"]].copy()
        out["predicted"] = [NAMES[p] for p in ps]
        out["confidence"] = probs.max(1).round(4)
        out.to_csv(RESULTS / f"{tag}_predictions.csv", index=False)
        report = classification_report(ys, ps, labels=SHARED, zero_division=0,
                                       target_names=[NAMES[i] for i in SHARED])
        (RESULTS / f"{tag}_report.txt").write_text(report)
        plot_confusion(ys, ps, f"{a.name}: {source} {a.split}", RESULTS / f"{tag}_confusion.png")
        crop = lambda i: NAMES[i].split("_")[0]
        summary[source] = {
            "images": len(ys),
            "macro_f1": float(macro_f1(ys, ps)),
            "macro_f1_95": interval(ys, ps),
            "accuracy": float((ys == ps).mean()),
            "right_crop": float(np.mean([crop(y) == crop(p) for y, p in zip(ys, ps)])),
            "mean_confidence_when_wrong": float(probs.max(1)[ys != ps].mean()) if (ys != ps).any() else None,
        }
        print(f"\n== {source} {a.split}\n{report}")
    summary["gap"] = summary["plantvillage"]["macro_f1"] - summary["plantdoc"]["macro_f1"]
    (RESULTS / f"{a.name}_{a.split}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
