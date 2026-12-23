"""Clean both datasets and write data/splits.csv. Run once, before training.

The aim is that no leaf appears in more than one split. Otherwise the test score
rewards memory instead of learning.
"""
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor

import imagehash
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import CLASSES, FARM, LEAF_MAP, PLANTDOC, PLANTVILLAGE, RESULTS, ROOT, SPLITS, open_image

from farm import FARM_CLASSES, group_photos, turned_views, without_copies

SEED = 42
EXT = {".jpg", ".jpeg", ".png"}
NEAR = 6           # hashes differing by this many bits of 64, or fewer, count as the same photo
FRAME_BLOCK = 20   # consecutive camera frames kept together when the leaf is unknown


def list_images():
    rows = []

    def add(folder, label, source, split):
        assert folder.is_dir(), f"Missing folder: {folder}"
        rows.extend((str(p.relative_to(ROOT)), label, source, split)
                    for p in sorted(folder.iterdir()) if p.suffix.lower() in EXT)

    for name, (pv, pd_) in CLASSES.items():
        if pv:
            add(PLANTVILLAGE / pv, name, "plantvillage", "")
        if pd_:
            add(PLANTDOC / "train" / pd_, name, "plantdoc", "pool")
            add(PLANTDOC / "test" / pd_, name, "plantdoc", "test")
    for name, folder in FARM_CLASSES.items():
        add(FARM / folder, name, "farm", "")
    return pd.DataFrame(rows, columns=["path", "label", "source", "split"])


def fingerprint(path):
    """(exact file hash, perceptual hash), or None if the image cannot be read."""
    try:
        md5 = hashlib.md5((ROOT / path).read_bytes()).hexdigest()
        return md5, str(imagehash.phash(open_image(ROOT / path)))
    except Exception:
        return None


def leaf_id(path, leaf_map):
    """Best available guess at which physical leaf a PlantVillage photo shows."""
    folder, stem = path.split("/")[-2], path.split("/")[-1].rsplit(".", 1)[0]
    name = stem.split("___", 1)[-1].lower().strip()
    for entry in leaf_map.get(name, []):            # 1. the dataset's own leaf numbers
        if entry.startswith(folder + ":::"):
            return entry
    m = re.match(r"(.*leaf \d+)", name)             # 2. 'GH_HL Leaf 259.1' -> leaf 259
    if m:
        return f"{folder}|{m[1]}"
    m = re.match(r"(.*?)(\d+)", name)               # 3. neighbouring camera frames
    if m:
        return f"{folder}|{m[1]}|{int(m[2]) // FRAME_BLOCK}"
    return path


def merge_groups(groups, pairs):
    """Join groups linked by a duplicate pair (union-find)."""
    parent = {g: g for g in groups}

    def root(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for a, b in pairs:
        parent[root(a)] = root(b)
    return [root(g) for g in groups]


def near_pairs(a, b):
    """Index pairs (i, j) whose perceptual hashes are nearly the same."""
    bits = lambda s: np.array([imagehash.hex_to_hash(h).hash.ravel() for h in s])
    dist = (bits(a)[:, None, :] != bits(b)[None, :, :]).sum(-1)
    return list(zip(*np.where(dist <= NEAR)))


def split_plantvillage(df):
    leaf_map = json.loads(LEAF_MAP.read_text())
    df = df.drop_duplicates("md5").reset_index(drop=True)
    groups = [leaf_id(p, leaf_map) for p in df.path]
    first = {}
    pairs = [(g, first.setdefault(h, g)) for g, h in zip(groups, df.phash)]
    df["group"] = merge_groups(groups, pairs)
    folds = StratifiedGroupKFold(10, shuffle=True, random_state=SEED).split(df, df.label, df.group)
    df["split"] = "train"
    for split, (_, idx) in zip(("test", "val"), folds):   # 10% each
        df.loc[idx, "split"] = split
    return df


def farm_views(path):
    return turned_views(open_image(ROOT / path))


def split_farm(df, notes, pool):
    df = df.drop_duplicates("md5").reset_index(drop=True)
    kinds = df.groupby("phash").label.transform("nunique")
    notes["farm_same_photo_two_labels_removed"] = df.path[kinds > 1].tolist()
    parts = []
    for label, part in df[kinds == 1].groupby("label"):
        part = part.reset_index(drop=True)
        part = part.iloc[without_copies(list(pool.map(farm_views, part.path, chunksize=16)))].copy()
        part["group"] = [f"{label}|{g}" for g in group_photos(part.path.tolist())]
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    notes["farm_copies_removed"] = int((kinds == 1).sum()) - len(out)
    folds = StratifiedGroupKFold(8, shuffle=True, random_state=SEED).split(out, out.label, out.group)
    out["split"] = "train"
    for split, (_, idx) in zip(("test", "val"), folds):
        out.loc[idx, "split"] = split
    return out


def split_plantdoc(df, notes):
    test = df[df.split == "test"].reset_index(drop=True)        # never modified
    pool = df[df.split == "pool"].drop_duplicates("md5").reset_index(drop=True)

    leaked = sorted({i for i, _ in near_pairs(pool.phash, test.phash)})
    notes["plantdoc_train_images_also_in_test_removed"] = pool.path[leaked].tolist()
    pool = pool.drop(index=leaked).reset_index(drop=True)

    pairs = [(i, j) for i, j in near_pairs(pool.phash, pool.phash) if i < j]
    clash = sorted({k for i, j in pairs if pool.label[i] != pool.label[j] for k in (i, j)})
    notes["plantdoc_same_photo_two_labels_removed"] = pool.path[clash].tolist()
    pool["group"] = merge_groups([str(i) for i in range(len(pool))],
                                 [(str(i), str(j)) for i, j in pairs])
    pool = pool.drop(index=clash).reset_index(drop=True)

    folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(pool, pool.label, pool.group)
    pool["split"] = "train"
    pool.loc[next(folds)[1], "split"] = "val"
    test["group"] = "test"
    notes["plantdoc_near_duplicates_inside_test_kept"] = [
        [test.path[i], test.path[j]] for i, j in near_pairs(test.phash, test.phash) if i < j]
    return pd.concat([pool, test])


def main():
    df = list_images()
    notes = {"images_listed": len(df)}
    with ProcessPoolExecutor() as pool:
        prints = list(pool.map(fingerprint, df.path, chunksize=64))
    ok = [p is not None for p in prints]
    notes["unreadable"] = df.path[[not o for o in ok]].tolist()
    df = df[ok].reset_index(drop=True)
    df[["md5", "phash"]] = [p for p in prints if p]

    pv = split_plantvillage(df[df.source == "plantvillage"])
    pdoc = split_plantdoc(df[df.source == "plantdoc"], notes)
    with ProcessPoolExecutor() as pool:
        farm = split_farm(df[df.source == "farm"], notes, pool)

    per_group = pd.concat([pv, farm]).groupby("group").split.nunique()
    assert per_group.max() == 1, "a leaf is in two splits"

    out = pd.concat([pv, pdoc, farm])
    notes["images_kept"] = len(out)
    out[["path", "label", "source", "split", "group"]].to_csv(SPLITS, index=False)
    RESULTS.mkdir(exist_ok=True)
    counts = pd.crosstab(out.label, [out.source, out.split]).reindex(CLASSES)
    counts.columns = ["_".join(c) for c in counts.columns]
    counts.to_csv(RESULTS / "class_counts.csv")
    (RESULTS / "data_cleaning.json").write_text(json.dumps(notes, indent=2))
    print(counts.to_string(), "\n\nTotals:\n", counts.sum().to_string(), sep="")
    for k, v in notes.items():
        print(f"{k}: {len(v) if isinstance(v, list) else v}")


if __name__ == "__main__":
    main()
