"""Train one of the three models. Everything except the training images is identical.

    baseline    Model A: lab photos, light augmentation
    augmented   Model B: lab photos with new backgrounds and field-style augmentation
    mixed       Model C: Model B plus the PlantDoc training photos

    python src/train.py --model baseline             full run
    python src/train.py --model baseline --resume    continue after an interruption
    python src/train.py --limit 640 --head-epochs 1 --full-epochs 1 --name trial    quick trial
"""
import argparse
import csv
import time

import pandas as pd
import timm
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from common import CHECKPOINTS, EVAL_TF, NAMES, RESULTS, TRAIN_TF, device, get_split, make_loader

EPOCH_IMAGES = 30000   # images drawn per epoch when lab and field photos are mixed
SHARES = {"plantvillage": 0.45, "plantdoc": 0.25, "farm": 0.30}   # of each epoch in a mixed run


def set_phase(model, head_only):
    """Phase 1 trains only the new last layer; phase 2 trains everything, gently."""
    for p in model.parameters():
        p.requires_grad = not head_only
    for p in model.get_classifier().parameters():
        p.requires_grad = True
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=1e-3 if head_only else 1e-4)


def mixed_frame(lab):
    """All training photos, each with its chance of being drawn."""
    frame = pd.concat([lab, get_split("plantdoc", "train"), get_split("farm", "train")], ignore_index=True)
    frame["weight"] = frame.source.map(SHARES) / frame.source.map(frame.source.value_counts())
    return frame


def training_loader(kind, lab):
    if kind == "baseline":
        return make_loader(lab, TRAIN_TF, shuffle=True)
    from field import FieldLeaves
    frame, sampler = lab, None
    if kind == "mixed":
        frame = mixed_frame(lab)
        sampler = WeightedRandomSampler(frame.weight.tolist(), min(EPOCH_IMAGES, len(frame)))
    return DataLoader(FieldLeaves(frame), batch_size=64, shuffle=sampler is None, sampler=sampler,
                      num_workers=6, persistent_workers=True)


def train_epoch(model, loader, loss_fn, opt, dev):
    model.train()
    total = seen = 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad()                # clear old gradients
        loss = loss_fn(model(x), y)    # how wrong are we?
        loss.backward()                # which weights caused it?
        opt.step()                     # adjust them
        total += loss.item() * len(y)
        seen += len(y)
    return total / seen


@torch.no_grad()
def predict(model, loader, dev):
    """True labels and class probabilities for every image."""
    model.eval()
    ys, probs = [], []
    for x, y in loader:
        probs.append(model(x.to(dev)).softmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(probs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["baseline", "augmented", "mixed"], default="baseline")
    ap.add_argument("--name", help="name for saved files; defaults to the model")
    ap.add_argument("--head-epochs", type=int, default=2)
    ap.add_argument("--full-epochs", type=int, default=10)
    ap.add_argument("--limit", type=int, help="use only this many images, for a trial")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    a.name = a.name or a.model

    torch.manual_seed(42)
    dev = device()
    train, val = get_split("plantvillage", "train"), get_split("plantvillage", "val")
    if a.model == "mixed":
        val = pd.concat([val, get_split("farm", "val")], ignore_index=True)
    # Classes seen rarely get a larger weight, softened so that no class is pushed too hard.
    seen = mixed_frame(train).groupby("label").weight.sum() if a.model == "mixed" else train.label.value_counts(normalize=True)
    seen = torch.tensor(seen.reindex(NAMES, fill_value=0).values, dtype=torch.float32)
    weight = torch.where(seen > 0, seen.clamp(min=1e-6) ** -0.5, 0)
    loss_fn = nn.CrossEntropyLoss(weight=(weight / (weight * seen).sum()).to(dev))
    if a.limit:
        train, val = (d.sample(min(a.limit, len(d)), random_state=42) for d in (train, val))
    train_dl = training_loader(a.model, train)
    val_dl = make_loader(val, EVAL_TF)

    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=len(NAMES)).to(dev)
    opt = set_phase(model, head_only=a.head_epochs > 0)
    start, best, history = 0, -1.0, []
    CHECKPOINTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    last_path, best_path = (CHECKPOINTS / f"{a.name}_{k}.pt" for k in ("last", "best"))

    if a.resume:
        ck = torch.load(last_path, map_location=dev)
        model.load_state_dict(ck["model"])
        start, best, history = ck["epoch"], ck["best"], ck["history"]
        opt = set_phase(model, head_only=start <= a.head_epochs and a.head_epochs > 0)
        opt.load_state_dict(ck["opt"])
        print(f"Resuming after epoch {start}")

    print(f"{len(train)} training and {len(val)} validation images on {dev}", flush=True)
    for epoch in range(start, a.head_epochs + a.full_epochs):
        if epoch == a.head_epochs and epoch > 0:
            opt = set_phase(model, head_only=False)
        t = time.time()
        loss = train_epoch(model, train_dl, loss_fn, opt, dev)
        ys, probs = predict(model, val_dl, dev)
        f1 = f1_score(ys, probs.argmax(1), average="macro", zero_division=0)
        history.append({"epoch": epoch + 1, "phase": "head" if epoch < a.head_epochs else "full",
                        "train_loss": round(loss, 4), "val_macro_f1": round(f1, 4),
                        "seconds": round(time.time() - t)})
        print(history[-1], flush=True)
        if f1 > best:
            best = f1
            torch.save({"model": model.state_dict(), "names": NAMES, "epoch": epoch + 1}, best_path)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1,
                    "names": NAMES, "best": best, "history": history}, last_path)
        with open(RESULTS / f"{a.name}_history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, history[0])
            w.writeheader()
            w.writerows(history)


if __name__ == "__main__":
    main()
