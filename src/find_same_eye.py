"""Find identical photographs and repeated photographs of the same eye in FIVES.

SIFT keypoints of every pair of images are compared, then the matches must agree
on one rotation, scale and shift. Writes data/manifests/same_eye_pairs.csv.
"""
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from PIL import Image

from .build_cache import CACHE, ROOT
from .dataset import DEFAULT_ROOT, _find_pairs

FEATURES = 500
CANDIDATE_MATCHES = 12
OUTPUT = ROOT / "data" / "manifests" / "same_eye_pairs.csv"


def describe(item):
    split, path = item
    image = np.asarray(Image.open(CACHE / "512" / split / "input" / path.name))
    disc = cv2.erode((image > 40).astype(np.uint8), np.ones((25, 25), np.uint8))
    points, vectors = cv2.SIFT_create(FEATURES).detectAndCompute(image, disc)
    vectors = np.zeros((0, 128), np.float32) if vectors is None else vectors[:FEATURES]
    vectors = np.sqrt(vectors / np.maximum(vectors.sum(1, keepdims=True), 1e-6))
    padded = np.zeros((FEATURES, 128), np.float32)
    padded[: len(vectors)] = vectors
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    return np.array([p.pt for p in points[:FEATURES]]), padded, digest


def main() -> None:
    items = [(s, p) for s in ("train", "test") for p, _ in _find_pairs(DEFAULT_ROOT, s)]
    with ThreadPoolExecutor(6) as pool:
        points, vectors, digests = zip(*pool.map(describe, items))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bank = torch.from_numpy(np.stack(vectors)).to(device, torch.float16)

    found = []
    for i in range(len(items) - 1):
        for start in range(i + 1, len(items), 100):
            others = bank[start : start + 100]
            similarity = torch.matmul(bank[i], others.transpose(1, 2)).float()
            best, index = similarity.topk(2, dim=2)
            distance = (2 - 2 * best).clamp_min(0).sqrt()
            backward = similarity.argmax(dim=1)
            mutual = backward.gather(1, index[..., 0]) == torch.arange(FEATURES, device=device)
            good = mutual & (distance[..., 0] < 0.75 * distance[..., 1]) & (best[..., 0] > 0.5)
            for offset in torch.nonzero(good.sum(1) >= CANDIDATE_MATCHES)[:, 0].tolist():
                j = start + offset
                source = good[offset].nonzero()[:, 0].cpu().numpy()
                target = index[offset, source, 0].cpu().numpy()
                valid = (source < len(points[i])) & (target < len(points[j]))
                source, target = source[valid], target[valid]
                if len(source) < 4:
                    continue
                matrix, inliers = cv2.estimateAffinePartial2D(
                    points[i][source], points[j][target], ransacReprojThreshold=4
                )
                count = 0 if matrix is None else int(inliers.sum())
                scale = 0 if matrix is None else float(np.hypot(*matrix[:, 0]))
                if not 0.7 < scale < 1.4:
                    continue
                found.append((count, scale, i, j))
    found.sort(reverse=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split_a", "image_a", "split_b", "image_b", "inliers", "scale", "identical"])
        for count, scale, i, j in found:
            writer.writerow([items[i][0], items[i][1].name, items[j][0], items[j][1].name,
                             count, f"{scale:.3f}", digests[i] == digests[j]])
    print(f"{len(found)} candidate pairs written to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
