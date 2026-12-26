"""Store resized copies of FIVES so that training does not decode 2048 px files.

data/processed/<size>/<split>/{input,rgb,mask}/<name>.png
The original files are only read.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "processed"


def _build(task) -> None:
    import cv2
    from .preprocessing import preprocess_image, preprocess_mask

    cv2.setNumThreads(1)
    split, image_path, mask_path, sizes = task
    with Image.open(image_path) as image, Image.open(mask_path) as mask:
        image, mask = image.convert("RGB"), mask.convert("L")
    for size in sizes:
        shape = (size, size)
        arrays = {
            "input": np.rint(preprocess_image(image, shape)[0].numpy() * 255),
            "rgb": np.asarray(image.resize(shape, Image.Resampling.BILINEAR)),
            "mask": preprocess_mask(mask, shape)[0].numpy() * 255,
        }
        for kind, pixels in arrays.items():
            target = CACHE / str(size) / split / kind / image_path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels.astype(np.uint8)).save(target, compress_level=1)


def main() -> None:
    from .dataset import DEFAULT_ROOT, _find_pairs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[512, 1024])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    tasks = [
        (split, *pair, args.sizes)
        for split in ("train", "test")
        for pair in _find_pairs(DEFAULT_ROOT, split)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for done, _ in enumerate(pool.map(_build, tasks, chunksize=4), 1):
            if done % 100 == 0:
                print(f"{done}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
