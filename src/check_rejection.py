"""Does the detector refuse photos it should not answer?

    python src/check_rejection.py --split val     while making choices
    python src/check_rejection.py --split test    final numbers

Uses everyday non-leaf photos (Imagenette). Version 1 was also tested on other plants,
but those plants are now part of the task.
"""
import argparse
import json

import numpy as np

from common import EVAL_TF, RESULTS, ROOT, device, open_image
from predictor import Detector


def nonleaf(split, per_class=10):
    paths = []
    for folder in sorted((ROOT / "data/nonleaf_raw/imagenette2-160/val").iterdir()):
        files = sorted(folder.iterdir())
        pick = np.random.default_rng(42).permutation(len(files))
        pick = pick[:per_class] if split == "val" else pick[per_class:2 * per_class]
        paths += [files[i] for i in pick]
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    a = ap.parse_args()
    det = Detector(dev=device())
    groups = {"non_leaf": nonleaf(a.split)}
    out = {}
    for name, paths in groups.items():
        res = [det.predict(open_image(p)) for p in paths]
        wrong = [(r["label"], round(r["confidence"], 2), str(p.relative_to(ROOT)))
                 for r, p in zip(res, paths) if r["sure"]]
        out[name] = {"photos": len(paths), "rejected": len(paths) - len(wrong),
                     "share_rejected": 1 - len(wrong) / len(paths), "wrongly_answered": wrong}
        print(f"{name}: {out[name]['rejected']}/{len(paths)} rejected")
    (RESULTS / f"rejection_{a.split}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
