import argparse
import math
from pathlib import Path
from random import Random

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
from PIL import Image

from .dataset import FivesDataset, load_fives_datasets
from .evaluate_unet import DEFAULT_CHECKPOINT
from .unet import UNet


@torch.inference_mode()
def browse(
    model: UNet,
    dataset: FivesDataset,
    device: torch.device,
    seed: int | None,
) -> None:
    order = list(range(len(dataset)))
    Random(seed).shuffle(order)
    position = 0

    figure, grid = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    axes = grid.ravel()
    empty = np.zeros((1, 1))
    original_panel = axes[0].imshow(np.zeros((1, 1, 3), dtype=np.uint8))
    input_panel, reference_panel, prediction_panel = [
        axis.imshow(empty, cmap="gray", vmin=0, vmax=1) for axis in axes[1:4]
    ]
    uncertainty_panel = axes[4].imshow(empty, cmap="magma", vmin=0, vmax=1)
    figure.colorbar(uncertainty_panel, ax=axes[4], fraction=0.05, pad=0.04)
    error_colors = ListedColormap(["#38bdf8", "#101014", "#fb713d"])
    error_panel = axes[5].imshow(
        empty, cmap=error_colors, vmin=-1.5, vmax=1.5, interpolation="nearest"
    )
    error_key = figure.colorbar(error_panel, ax=axes[5], fraction=0.05, pad=0.04)
    error_key.set_ticks([-1, 0, 1], labels=["Missed vessel", "Match", "Extra vessel"])
    for axis, title in zip(
        axes, ("Original RGB", "Model input", "Reference", "Prediction", "Entropy", "Error map")
    ):
        axis.set_title(title)
        axis.axis("off")

    heading = figure.suptitle("")

    @torch.inference_mode()
    def show_image() -> None:
        index = order[position]
        image_path, _ = dataset.pairs[index]
        image, reference = dataset[index]
        probabilities = model(image.unsqueeze(0).to(device))[0, 0].sigmoid()
        entropy = (
            torch.special.entr(probabilities) + torch.special.entr(1 - probabilities)
        ) / math.log(2)
        prediction = (probabilities > 0.5).cpu().numpy()
        reference_mask = reference[0].numpy().astype(bool)
        errors = prediction.astype(np.int8) - reference_mask.astype(np.int8)
        total = np.count_nonzero(prediction) + np.count_nonzero(reference_mask)
        overlap = np.count_nonzero(prediction & reference_mask)
        dice = 2 * overlap / total if total else 1.0
        axes[3].set_title(f"Prediction | Dice {dice:.4f}")
        with Image.open(image_path) as original:
            rgb = np.array(original.convert("RGB").resize(dataset.size, Image.Resampling.BILINEAR))

        for panel, pixels in (
            (original_panel, rgb),
            (input_panel, image[0].numpy()),
            (reference_panel, reference_mask),
            (prediction_panel, prediction),
            (uncertainty_panel, entropy.cpu().numpy()),
            (error_panel, errors),
        ):
            height, width = pixels.shape[:2]
            panel.set_data(pixels)
            panel.set_extent((-0.5, width - 0.5, height - 0.5, -0.5))

        heading.set_text(
            f"{image_path.name}  |  {position + 1}/{len(order)}  |  "
            "Left / Right to browse, Esc to close"
        )
        figure.canvas.draw_idle()

    def on_key(event) -> None:
        nonlocal position
        if event.key in ("left", "right"):
            step = 1 if event.key == "right" else -1
            position = (position + step) % len(order)
            show_image()
        elif event.key == "escape":
            plt.close(figure)

    figure.canvas.mpl_connect("key_press_event", on_key)
    show_image()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Browse U-Net predictions and pixel entropy.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--seed", type=int, help="Repeat the same shuffled order.")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    for action in ("keymap.back", "keymap.forward"):
        plt.rcParams[action] = [
            key for key in plt.rcParams[action] if key not in ("left", "right")
        ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = UNet().to(device).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    browse(model, load_fives_datasets()[args.split], device, args.seed)


if __name__ == "__main__":
    main()
