"""One evaluation protocol for every model.

A model returns vessel probabilities at its own input size. They are enlarged to
the original 2048 px mask with bilinear interpolation and thresholded at 0.5.
Uncertainty is compared with the errors at the model input size.
"""
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .dataset import SPLIT_FILE, load_fives_datasets

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "evaluation"
WIDTH_EDGES = (0, 5, 10, 20, np.inf)  # px at 2048


def average_precision(score: np.ndarray, target: np.ndarray) -> float:
    """Area under the precision-recall curve, with tied scores handled together."""
    if not target.any():
        return float("nan")
    order = np.argsort(-score, kind="stable")
    score, target = score[order], target[order]
    ends = np.append(np.flatnonzero(np.diff(score)), len(score) - 1)
    hits = np.cumsum(target)[ends]
    precision = hits / (ends + 1)
    recall = hits / hits[-1]
    return float(np.sum(np.diff(recall, prepend=0) * precision))


def binary_entropy(probability: np.ndarray) -> np.ndarray:
    p = np.clip(probability.astype(np.float64), 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def score_image(task) -> dict:
    import cv2
    from .vessel_geometry import centreline, field_of_view, width_map

    cv2.setNumThreads(1)
    image_path, mask_path, probability, uncertainty = task
    with Image.open(mask_path) as mask:
        reference = np.array(mask.convert("L")) > 0
    with Image.open(image_path) as image:
        fov = field_of_view(np.array(image.convert("RGB")))
    height, width = reference.shape
    large = cv2.resize(probability.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    prediction = large > 0.5
    tp = np.count_nonzero(prediction & reference)
    fp = np.count_nonzero(prediction & ~reference)
    fn = np.count_nonzero(~prediction & reference)
    tn = np.count_nonzero(~prediction & ~reference & fov)
    reference_line, predicted_line = centreline(reference), centreline(prediction)
    line_recall = prediction[reference_line].mean() if reference_line.any() else np.nan
    line_precision = reference[predicted_line].mean() if predicted_line.any() else 0.0
    total = line_recall + line_precision
    row = {
        "image": image_path.name,
        "dice": 2 * tp / max(2 * tp + fp + fn, 1),
        "iou": tp / max(tp + fp + fn, 1),
        "sensitivity": tp / max(tp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "specificity_fov": tn / max(tn + np.count_nonzero(prediction & ~reference & fov), 1),
        "cldice": 2 * line_recall * line_precision / total if total > 0 else 0.0,
    }
    widths = width_map(reference)[reference_line]
    found = prediction[reference_line]
    for low, high in zip(WIDTH_EDGES, WIDTH_EDGES[1:]):
        chosen = (widths >= low) & (widths < high)
        row[f"centreline_recall_w{low}"] = found[chosen].mean() if chosen.any() else np.nan

    size = probability.shape[::-1]
    small_reference = np.asarray(
        Image.fromarray(reference.astype(np.uint8)).resize(size, Image.Resampling.NEAREST)) > 0
    small_fov = np.asarray(
        Image.fromarray(fov.astype(np.uint8)).resize(size, Image.Resampling.NEAREST)) > 0
    small_prediction = probability > 0.5
    overlap = np.count_nonzero(small_prediction & small_reference)
    row["dice_model_size"] = 2 * overlap / max(small_prediction.sum() + small_reference.sum(), 1)
    error = (small_prediction != small_reference)[small_fov]
    row["error_rate_fov"] = error.mean()
    row["entropy_auprc"] = average_precision(binary_entropy(probability)[small_fov], error)
    if uncertainty is not None:
        row["uncertainty_auprc"] = average_precision(uncertainty[small_fov], error)
    confidence, truth = probability[small_fov], small_reference[small_fov]
    bins = np.minimum((confidence * 15).astype(int), 14)
    count = np.bincount(bins, minlength=15)
    gap = np.abs(np.bincount(bins, confidence, 15) - np.bincount(bins, truth, 15))
    row["ece_fov"] = gap.sum() / count.sum()
    return row


@torch.inference_mode()
def evaluate_model(predict, name: str, split: str, *, size: int = 512, kind: str = "input",
                   limit: int | None = None, load=None, workers: int = 6) -> dict:
    """Score a model on one subset and save per-image and mean results.

    predict(batch of one) returns probabilities, or (probabilities, uncertainty).
    load(path) can replace the standard input, for models with their own preprocessing.
    """
    dataset = load_fives_datasets(size=(size, size), kind=kind)[split]
    dataset.pairs = dataset.pairs[:limit]
    began = time.time()
    folder = OUTPUT / f"{name}_{split}" if limit is None else OUTPUT / f"{name}_{split}_first{limit}"
    (folder / "probability").mkdir(parents=True, exist_ok=True)

    def tasks():
        for index, (image_path, mask_path) in enumerate(dataset.pairs):
            image = load(image_path) if load else dataset[index][0]
            result = predict(image[None])
            result, spread = result if isinstance(result, tuple) else (result, None)
            probability = result[0, 0].float().cpu().numpy()
            Image.fromarray(np.rint(probability * 255).astype(np.uint8)).save(
                folder / "probability" / image_path.name)
            if spread is not None:
                spread = spread[0, 0].float().cpu().numpy()
                np.save(folder / "probability" / f"{image_path.stem}_uncertainty.npy",
                        spread.astype(np.float16))
            yield image_path, mask_path, probability, spread

    with ProcessPoolExecutor(workers) as pool:
        rows = [future.result() for future in [pool.submit(score_image, t) for t in tasks()]]
    with SPLIT_FILE.open(newline="") as file:
        leaked = {r["image"]: r["eye_in_official_train"] == "True"
                  for r in csv.DictReader(file) if r["subset"] == split}
    for row in rows:
        row["eye_in_official_train"] = leaked[row["image"]]
    metrics = [key for key in rows[0] if key not in ("image", "eye_in_official_train")]

    def average(chosen):
        return {key: float(np.nanmean([row[key] for row in chosen])) for key in metrics}

    summary = {"model": name, "split": split, "size": size, "images": len(rows), "mean": average(rows)}
    if split == "test":
        clean = [row for row in rows if not row["eye_in_official_train"]]
        summary["images_without_shared_eyes"] = len(clean)
        summary["mean_without_shared_eyes"] = average(clean)
    with (folder / "per_image.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{name} on {split}: {len(rows)} images in {time.time() - began:.0f} s", flush=True)
    for key, value in summary["mean"].items():
        print(f"  {key:26s} {value:.4f}")
    return summary
