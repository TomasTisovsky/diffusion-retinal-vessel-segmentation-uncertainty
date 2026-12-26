"""Build the train/validation/test split used by every model in the thesis.

Rules
- The official FIVES test set stays complete.
- Training eyes that also occur in the official test set are excluded.
- Of byte-identical photographs only the first one is kept.
- Training images with an empty reference mask are excluded.
- Photographs of the same eye always stay in the same subset.
- 20 % of the remaining images form the validation set, balanced by disease.
Writes data/manifests/split.csv.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data" / "manifests"
SPLIT_FILE = MANIFESTS / "split.csv"
MIN_INLIERS = 9  # checked by eye: pairs with 9 or more match, 5 or fewer do not
VAL_FRACTION = 0.2
SEED = 42


def main() -> None:
    from .dataset import DEFAULT_ROOT, _find_pairs

    pairs = {(s, image.name): mask for s in ("train", "test")
             for image, mask in _find_pairs(DEFAULT_ROOT, s)}
    parent = {key: key for key in pairs}

    def find(key):
        while parent[key] != key:
            key = parent[key]
        return key

    reasons = {}
    with (MANIFESTS / "same_eye_pairs.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if int(row["inliers"]) < MIN_INLIERS:
                continue
            a, b = (row["split_a"], row["image_a"]), (row["split_b"], row["image_b"])
            parent[find(b)] = find(a)
            if row["identical"] == "True" and a[0] == b[0] == "train":
                reasons[max(a, b)] = "identical photograph"
    groups = defaultdict(list)
    for key in pairs:
        groups[find(key)].append(key)
    group_id = {key: number for number, root in enumerate(sorted(groups)) for key in groups[root]}

    mixed = {root for root, keys in groups.items() if {k[0] for k in keys} == {"train", "test"}}
    for key, mask in pairs.items():
        if key[0] != "train":
            continue
        if find(key) in mixed:
            reasons[key] = "same eye in official test"
        elif not np.asarray(Image.open(mask).convert("L")).any():
            reasons[key] = "empty reference mask"

    kept = defaultdict(list)
    for root, keys in sorted(groups.items()):
        keys = [k for k in keys if k[0] == "train" and k not in reasons]
        if keys:
            kept[keys[0][1][-5]].append(keys)
    validation = set()
    for disease, eyes in sorted(kept.items()):
        Random(SEED).shuffle(eyes)
        target = round(VAL_FRACTION * sum(map(len, eyes)))
        chosen = 0
        for keys in eyes:
            if chosen + len(keys) <= target:
                validation.update(keys)
                chosen += len(keys)

    with SPLIT_FILE.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "official_split", "subset", "eye_group", "eye_in_official_train", "reason"])
        for key in sorted(pairs):
            subset = ("test" if key[0] == "test" else "excluded" if key in reasons
                      else "val" if key in validation else "train")
            writer.writerow([key[1], key[0], subset, group_id[key],
                             key[0] == "train" or find(key) in mixed, reasons.get(key, "")])
    with SPLIT_FILE.open(newline="") as file:
        rows = list(csv.DictReader(file))
    print(Counter((r["subset"], r["image"][-5]) for r in rows))
    print(Counter(r["subset"] for r in rows), Counter(r["reason"] for r in rows if r["reason"]))
    print("Test images whose eye is in official train:",
          sum(r["subset"] == "test" and r["eye_in_official_train"] == "True" for r in rows))
    seen = defaultdict(set)
    for r in rows:
        if r["subset"] != "excluded":
            seen[r["eye_group"]].add(r["subset"])
    assert all(len(s) == 1 for s in seen.values()), "an eye occurs in two subsets"


if __name__ == "__main__":
    main()
