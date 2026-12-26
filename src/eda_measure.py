"""Measure every FIVES image and mask at 2048 px for the exploratory analysis.

Writes outputs/EDA_full/images.csv (one row per image) and vessels.npz
(a random sample of centreline points with width, contrast and branch distance).
"""
import csv
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "EDA_full"
DISEASES = {"A": "AMD", "D": "DR", "G": "Glaucoma", "N": "Normal"}
WIDTH_EDGES = (0, 5, 10, 20, np.inf)  # px at 2048
SAMPLE = 2000


def load_quality(path: Path) -> dict[tuple[str, str], tuple[int, int, int]]:
    import openpyxl

    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    scores = {}
    for split in ("train", "test"):
        rows = book[split.capitalize()].iter_rows(min_row=2, values_only=True)
        for disease, number, *values in rows:
            if disease is not None:
                scores[split, f"{int(number)}_{disease}"] = tuple(int(v) for v in values[:3])
    return scores


def measure(task):
    import cv2
    from .vessel_geometry import (branch_points, centreline, distance_to_branch,
                                  field_of_view, local_contrast, width_map)

    cv2.setNumThreads(1)
    split, image_path, mask_path, quality = task
    with Image.open(image_path) as image, Image.open(mask_path) as mask:
        same_size = image.size == mask.size
        rgb, grey = np.array(image.convert("RGB")), np.array(mask.convert("L"))
    binary = set(np.unique(grey)) <= {0, 255}
    vessel = grey > 0
    fov = field_of_view(rgb)
    green = rgb[..., 1]
    skeleton = centreline(vessel)
    widths = width_map(vessel)
    points = branch_points(skeleton)
    contrast = local_contrast(green, vessel, fov)
    rows, columns = np.nonzero(skeleton)
    w, c = widths[rows, columns], contrast[rows, columns]
    b = distance_to_branch(vessel.shape, points)[rows, columns]

    row = {
        "split": split, "image": image_path.stem, "disease": DISEASES[image_path.stem[-1]],
        "height": vessel.shape[0], "width": vessel.shape[1], "same_size": same_size,
        "binary_mask": binary, "IC": quality[0], "blur": quality[1], "LC": quality[2],
        "vessel_pct_image": 100 * vessel.mean(), "fov_pct": 100 * fov.mean(),
        "vessel_pct_fov": 100 * (vessel & fov).sum() / fov.sum(),
        "vessel_outside_fov_px": int((vessel & ~fov).sum()),
        "brightness": green[fov].mean(), "brightness_sd": green[fov].std(),
        "sharpness": cv2.Laplacian(cv2.GaussianBlur(green, (0, 0), 2), cv2.CV_32F)[fov].var(),
        "centreline_px": len(rows), "branch_points": len(points),
        "median_width": np.median(w) if len(w) else np.nan,
        "median_contrast": np.nanmedian(c) if len(c) else np.nan,
    }
    for size in (1024, 512):
        small = Image.fromarray(grey).resize((size, size), Image.Resampling.NEAREST)
        back = np.asarray(small.resize(grey.shape[::-1], Image.Resampling.NEAREST)) > 0
        total = back.sum() + vessel.sum()
        row[f"dice_ceiling_{size}"] = 2 * (back & vessel).sum() / total if total else np.nan
        kept = back[rows, columns]
        for low, high in zip(WIDTH_EDGES, WIDTH_EDGES[1:]):
            chosen = (w >= low) & (w < high)
            row[f"kept_{size}_w{low}"] = kept[chosen].mean() if chosen.any() else np.nan
        count = cv2.connectedComponents(np.asarray(small), connectivity=8)[0] - 1
        row[f"components_{size}"] = count
    row["components_2048"] = cv2.connectedComponents(grey, connectivity=8)[0] - 1
    for low, high in zip(WIDTH_EDGES, WIDTH_EDGES[1:]):
        row[f"share_w{low}"] = ((w >= low) & (w < high)).mean() if len(w) else np.nan

    seed = int(image_path.stem.split("_")[0]) + 1000 * (split == "test")
    pick = np.random.default_rng(seed).permutation(len(rows))[:SAMPLE]
    return row, np.stack([w[pick], c[pick], b[pick]], 1).astype(np.float32)


def main() -> None:
    from .dataset import DEFAULT_ROOT, _find_pairs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    quality = load_quality(DEFAULT_ROOT / "Quality Assessment.xlsx")
    tasks = [
        (split, image, mask, quality[split, image.stem])
        for split in ("train", "test")
        for image, mask in _find_pairs(DEFAULT_ROOT, split)
    ][: args.limit]
    rows, samples, owners = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for index, (row, sample) in enumerate(pool.map(measure, tasks)):
            rows.append(row)
            samples.append(sample)
            owners.append(np.full(len(sample), index))
            if (index + 1) % 100 == 0:
                print(f"{index + 1}/{len(tasks)}", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "images.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUTPUT / "vessels.npz", values=np.concatenate(samples),
                        image_index=np.concatenate(owners))
    print(f"Saved {len(rows)} rows to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
