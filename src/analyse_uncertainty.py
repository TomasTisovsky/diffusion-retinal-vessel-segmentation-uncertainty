"""Compare the models image by image and study the diffusion uncertainty (test set).

Writes outputs/uncertainty/: CSV tables and figures. Three questions are covered:
  1. paired differences between the models,
  2. how well uncertainty finds wrongly segmented pixels,
  3. how uncertainty changes with vessel width, branch distance and contrast.
Confidence intervals resample eyes, because some eyes were photographed twice.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

from .dataset import DEFAULT_ROOT, SPLIT_FILE, load_fives_datasets
from .eda_measure import ROOT, load_quality
from .evaluation import OUTPUT as EVALUATION
from .evaluation import binary_entropy

OUTPUT = ROOT / "outputs" / "uncertainty"
DIFFUSION = "diffusion_512_10x20"
MODELS = {DIFFUSION: "Diffusion", "frunet_ensemble": "FR-UNet",
          "mit_unet_mit_b0_512": "MiT-U-Net", "unet_512_large": "U-Net large", "unet_512": "U-Net"}
COMPARED = ["dice", "cldice", "sensitivity", "precision", "centreline_recall_w0", "error_rate_fov"]
REVIEWED = (0.01, 0.02, 0.05)  # share of retina pixels marked as uncertain
PROPERTIES = ["width", "contrast", "distance"]
EDGES = {"width": [0, 5, 7.5, 10, 15, 20, np.inf],
         "contrast": [-np.inf, 0.05, 0.10, 0.15, 0.20, 0.30, np.inf],
         "distance": [0, 10, 25, 50, 100, 200, np.inf]}  # px at 2048
MIN_POINTS = 30


def errors_found(score, error):
    """Share of the errors among the most uncertain pixels of one image.

    Probabilities are saved with 256 levels, which leaves many zero entropies.
    Only small shares are therefore used; AUPRC comes from evaluation.py, which
    had the exact values.
    """
    # Ties are broken at random so that flat regions are not favoured.
    order = np.lexsort((np.random.default_rng(0).random(len(score)), -score))
    hits = np.cumsum(error[order])
    return {f"found_{share:.2f}": hits[int(share * len(score)) - 1] / error.sum() for share in REVIEWED}


def measure(task):
    import cv2
    from .vessel_geometry import (branch_points, centreline, distance_to_branch,
                                  field_of_view, local_contrast, width_map)

    cv2.setNumThreads(1)
    image_path, mask_path = task
    name = image_path.stem
    with Image.open(image_path) as image, Image.open(mask_path) as mask:
        rgb, vessel = np.array(image.convert("RGB")), np.array(mask.convert("L")) > 0
    fov = field_of_view(rgb)
    size = (512, 512)
    small = {key: np.asarray(Image.fromarray(value.astype(np.uint8)).resize(
        size, Image.Resampling.NEAREST)) > 0 for key, value in (("vessel", vessel), ("fov", fov))}

    rows, maps = [], {}
    for model in MODELS:
        folder = EVALUATION / f"{model}_test" / "probability"
        with Image.open(folder / f"{name}.png") as image:
            probability = np.array(image).astype(np.float32) / 255
        error = ((probability > 0.5) != small["vessel"])[small["fov"]]
        scores = {"entropy": binary_entropy(probability).astype(np.float32)}
        spread = folder / f"{name}_uncertainty.npy"
        if spread.exists():
            scores["variance"] = np.load(spread).astype(np.float32)
        for kind, score in scores.items():
            rows.append({"image": name, "model": model, "score": kind, "error_rate": error.mean(),
                         "mean_uncertainty": score[small["fov"]].mean(),
                         **errors_found(score[small["fov"]], error)})
        if model == DIFFUSION:
            maps = {"probability": probability, **scores}
            inside = cv2.distanceTransform(small["vessel"].astype(np.uint8), cv2.DIST_L2, 5)
            outside = cv2.distanceTransform((~small["vessel"]).astype(np.uint8), cv2.DIST_L2, 5)
            border = (np.maximum(inside, outside) <= 1.5)[small["fov"]]
            near_border = {"errors": border[error].mean(), "area": border.mean()}

    large = {key: cv2.resize(value, vessel.shape[::-1], interpolation=cv2.INTER_LINEAR)
             for key, value in maps.items()}
    skeleton = centreline(vessel)
    contrast = local_contrast(rgb[..., 1], vessel, fov)
    distance = distance_to_branch(vessel.shape, branch_points(skeleton))
    keep = skeleton & fov & np.isfinite(contrast)
    points = np.stack([width_map(vessel)[keep], contrast[keep], distance[keep],
                       large["variance"][keep], large["entropy"][keep],
                       large["probability"][keep] <= 0.5], 1).astype(np.float32)
    return rows, points, {"image": name, "border_share_of_errors": near_border["errors"],
                          "border_share_of_area": near_border["area"],
                          "skipped_points": int(skeleton.sum() - keep.sum())}


class EyeBootstrap:
    """Percentile intervals of image means, resampling whole eyes."""

    def __init__(self, groups, repeats=5000, seed=42):
        _, index = np.unique(groups, return_inverse=True)
        count = index.max() + 1
        draws = np.random.default_rng(seed).multinomial(count, np.full(count, 1 / count), repeats)
        self.weights = draws[:, index].astype(np.float64)
        self.eyes = count

    def mean(self, values):
        values = np.asarray(values, float)
        known = np.isfinite(values)
        sums = self.weights @ np.where(known, values, 0)
        draws = sums / (self.weights @ known.astype(float))
        return (values[known].mean(), *np.percentile(draws, [2.5, 97.5]))


def compare_models(bootstrap, names):
    tables = {m: pd.read_csv(EVALUATION / f"{m}_test" / "per_image.csv").set_index("image").loc[names]
              for m in MODELS}
    rows = []
    for other in list(MODELS)[1:]:
        for metric in COMPARED:
            difference = (tables[DIFFUSION][metric] - tables[other][metric]).to_numpy()
            mean, low, high = bootstrap.mean(difference)
            known = difference[np.isfinite(difference)]
            rows.append({"other": MODELS[other], "metric": metric,
                         "diffusion": tables[DIFFUSION][metric].mean(), "reference": tables[other][metric].mean(),
                         "difference": mean, "low": low, "high": high,
                         "diffusion_higher_in_pct_images": 100 * (known > 0).mean(),
                         "p": stats.wilcoxon(known).pvalue})
    table = pd.DataFrame(rows)
    order = np.argsort(table.p.to_numpy())
    scaled = table.p.to_numpy()[order] * (len(table) - np.arange(len(table)))
    adjusted = np.empty(len(table))
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1)
    table["p_holm"] = adjusted
    return table, tables


def by_property(points, owner, count, bootstrap):
    rows = []
    for column, key in enumerate(PROPERTIES):
        edges = EDGES[key]
        bins = np.clip(np.digitize(points[:, column], edges) - 1, 0, len(edges) - 2)
        cell = owner * (len(edges) - 1) + bins
        cells = count * (len(edges) - 1)
        size = np.bincount(cell, minlength=cells).astype(float)
        for index, name in ((3, "variance"), (4, "entropy"), (5, "missed")):
            total = np.bincount(cell, points[:, index], cells)
            means = np.where(size >= MIN_POINTS, total / np.maximum(size, 1), np.nan).reshape(count, -1)
            for b in range(len(edges) - 1):
                mean, low, high = bootstrap.mean(means[:, b])
                rows.append({"property": key, "from": edges[b], "to": edges[b + 1], "value": name,
                             "mean": mean, "low": low, "high": high,
                             "images": int(np.isfinite(means[:, b]).sum()),
                             "points": int(size.reshape(count, -1)[:, b].sum())})
    return pd.DataFrame(rows)


def grid(points, owner, count):
    """Mean variance for width x contrast, averaged over images."""
    w, c = EDGES["width"], EDGES["contrast"]
    shape = (count, len(w) - 1, len(c) - 1)
    cell = np.ravel_multi_index((owner, np.clip(np.digitize(points[:, 0], w) - 1, 0, shape[1] - 1),
                                 np.clip(np.digitize(points[:, 1], c) - 1, 0, shape[2] - 1)), shape)
    size = np.bincount(cell, minlength=np.prod(shape)).reshape(shape).astype(float)
    total = np.bincount(cell, points[:, 3], np.prod(shape)).reshape(shape)
    means = np.where(size >= MIN_POINTS, total / np.maximum(size, 1), np.nan)
    images = np.isfinite(means).sum(0)
    with np.errstate(invalid="ignore"):
        average = np.nansum(means, 0) / images
    return np.where(images >= 20, average, np.nan)


def rank_effects(points, owner, count, bootstrap):
    """Spearman correlation and rank regression inside each image.

    Every variable is ranked and standardised within its image, so differences
    between images cannot create the effect. The regression holds the other two
    properties constant.
    """
    rows = []
    for index, target in ((3, "variance"), (5, "missed")):
        gram = np.zeros((count, 4, 4))
        for image in range(count):
            part = points[owner == image][:, [0, 1, 2, index]]
            ranks = stats.rankdata(part, axis=0)
            ranks -= ranks.mean(0)
            deviation = ranks.std(0)
            if len(part) >= MIN_POINTS and (deviation > 0).all():
                gram[image] = np.corrcoef(ranks.T)
        used = gram[:, 0, 0] > 0

        def solve(matrix):
            return np.linalg.solve(matrix[..., :3, :3], matrix[..., :3, 3:])[..., 0]

        average = gram[used].mean(0)
        draws = np.einsum("bi,ijk->bjk", bootstrap.weights[:, used], gram[used])
        draws /= bootstrap.weights[:, used].sum(1)[:, None, None]
        partial, partial_draws = solve(average), solve(draws)
        for k, key in enumerate(PROPERTIES):
            low, high = np.percentile(draws[:, k, 3], [2.5, 97.5])
            plow, phigh = np.percentile(partial_draws[:, k], [2.5, 97.5])
            rows.append({"target": target, "property": key, "spearman": average[k, 3], "low": low, "high": high,
                         "adjusted": partial[k], "adjusted_low": plow, "adjusted_high": phigh,
                         "images": int(used.sum())})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--reuse", action="store_true", help="Use the saved measurements.")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pairs = load_fives_datasets(size=(512, 512))["test"].pairs
    names = [image.name for image, _ in pairs]
    with SPLIT_FILE.open(newline="") as file:
        split = {r["image"]: r for r in csv.DictReader(file) if r["subset"] == "test"}
    bootstrap = EyeBootstrap([split[name]["eye_group"] for name in names])

    saved = OUTPUT / "centreline_points.npz"
    if not args.reuse:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(measure, pairs))
        np.savez_compressed(saved, points=np.concatenate([r[1] for r in results]),
                            owner=np.concatenate([np.full(len(r[1]), i) for i, r in enumerate(results)]))
        pd.DataFrame([row for r in results for row in r[0]]).to_csv(OUTPUT / "detection_per_image.csv", index=False)
        pd.DataFrame([r[2] for r in results]).to_csv(OUTPUT / "border_errors.csv", index=False)
    with np.load(saved) as data:
        points, owner = data["points"], data["owner"]
    found = pd.read_csv(OUTPUT / "detection_per_image.csv")

    comparison, tables = compare_models(bootstrap, names)
    comparison.to_csv(OUTPUT / "model_comparison.csv", index=False)

    order = [name[:-4] for name in names]
    rows = []
    for (model, kind), part in found.groupby(["model", "score"], sort=False):
        part = part.set_index("image").loc[order]
        exact = tables[model]
        part["error_rate"] = exact["error_rate_fov"].to_numpy()
        part["auprc"] = exact["entropy_auprc" if kind == "entropy" else "uncertainty_auprc"].to_numpy()
        for metric in ["error_rate", "auprc"] + [f"found_{s:.2f}" for s in REVIEWED]:
            mean, low, high = bootstrap.mean(part[metric])
            rows.append({"model": MODELS[model], "score": kind, "metric": metric,
                         "mean": mean, "low": low, "high": high})
    own = {k: p.set_index("image").loc[order] for k, p in found[found.model == DIFFUSION].groupby("score")}
    exact = tables[DIFFUSION]
    mean, low, high = bootstrap.mean(exact["uncertainty_auprc"] - exact["entropy_auprc"])
    rows.append({"model": "Diffusion", "score": "variance - entropy", "metric": "auprc",
                 "mean": mean, "low": low, "high": high})
    pd.DataFrame(rows).to_csv(OUTPUT / "detection.csv", index=False)

    by_property(points, owner, len(names), bootstrap).to_csv(OUTPUT / "by_property.csv", index=False)
    pd.DataFrame(grid(points, owner, len(names))).to_csv(OUTPUT / "width_contrast_grid.csv", index=False)
    rank_effects(points, owner, len(names), bootstrap).to_csv(OUTPUT / "rank_effects.csv", index=False)

    rows = []
    missed = points[:, 5] > 0
    for low, high in [(0, 5), (5, 10), (10, 20), (20, np.inf), (0, np.inf)]:
        chosen = missed & (points[:, 0] >= low) & (points[:, 0] < high)
        rows.append({"width_from": low, "width_to": high, "missed_points": int(chosen.sum()),
                     "missed_with_variance_below_0.01": (points[chosen, 3] < 0.01).mean()})
    pd.DataFrame(rows).to_csv(OUTPUT / "confident_misses.csv", index=False)

    quality = load_quality(DEFAULT_ROOT / "Quality Assessment.xlsx")
    images = pd.DataFrame({"image": order, "eye_group": [split[n]["eye_group"] for n in names],
                           "dice": tables[DIFFUSION]["dice"].to_numpy(),
                           "cldice": tables[DIFFUSION]["cldice"].to_numpy(),
                           "mean_variance": own["variance"]["mean_uncertainty"].to_numpy()})
    vessel_variance = np.bincount(owner, points[:, 3], len(names)) / np.maximum(np.bincount(owner, minlength=len(names)), 1)
    images["centreline_variance"] = vessel_variance
    images["good_quality"] = [min(quality["test", n]) == 1 for n in order]
    images["disease"] = [n[-1] for n in order]
    images.to_csv(OUTPUT / "images.csv", index=False)
    print(f"{len(names)} images, {bootstrap.eyes} eyes, {len(points):,} centreline points")


if __name__ == "__main__":
    main()
