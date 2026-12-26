import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview fundus image preprocessing.")
    parser.add_argument("image", type=Path, help="Path to an RGB image.")
    parser.add_argument("--mask", type=Path, help="Override the inferred FIVES mask path.")
    parser.add_argument("--gamma", type=float, default=0.7, help="Gamma exponent.")
    args = parser.parse_args()
    if not np.isfinite(args.gamma) or args.gamma <= 0:
        parser.error("--gamma must be a finite positive number.")

    mask_path = args.mask
    if mask_path is None:
        mask_path = args.image.parent.parent / "Ground truth" / args.image.name
    for path in (args.image, mask_path):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    with Image.open(args.image) as image:
        rgb = np.array(image.convert("RGB"))

    with Image.open(mask_path) as mask_image:
        mask = np.array(mask_image.convert("L")) > 0
    if rgb.shape[:2] != mask.shape:
        parser.error("The image and mask must have the same dimensions.")

    red, green, blue = rgb.transpose(2, 0, 1)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green)
    corrected = (clahe / 255.0) ** args.gamma

    fig, grid = plt.subplots(2, 4, figsize=(14, 8), layout="constrained")
    axes = grid.ravel()
    axes[0].imshow(rgb)
    axes[0].set_title("Original RGB")

    for axis, pixels, title, maximum in (
        (axes[1], red, "Red channel", 255),
        (axes[2], green, "Green channel", 255),
        (axes[3], blue, "Blue channel", 255),
        (axes[4], mask, "Reference vessel mask", 1),
        (axes[5], clahe, "Green + CLAHE", 255),
        (axes[6], corrected, f"Green + CLAHE + gamma {args.gamma:g}", 1),
    ):
        axis.imshow(pixels, cmap="gray", vmin=0, vmax=maximum)
        axis.set_title(title)

    for axis in axes:
        axis.axis("off")
    fig.suptitle(args.image.name)
    plt.show()


if __name__ == "__main__":
    main()
