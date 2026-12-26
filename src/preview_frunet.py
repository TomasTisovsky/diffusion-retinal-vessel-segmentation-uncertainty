"""Run the published Koehler et al. FR-UNet ensemble on FIVES examples."""

from pathlib import Path
import sys

import cv2
import matplotlib
import numpy as np
import torch
from PIL import Image

from .dataset import DEFAULT_ROOT, load_fives_datasets
from .preprocessing import preprocess_mask


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "checkpoints" / "koehler-frunet"
SIZE = (512, 512)


def main() -> None:
    weights = [UPSTREAM / "trained" / f"FRUNet_{i}.pth" for i in range(5)]
    if not all(path.is_file() for path in weights):
        raise FileNotFoundError(f"Expected five author checkpoints in {UPSTREAM / 'trained'}")

    sys.path[:0] = [str(UPSTREAM), str(ROOT / "checkpoints" / "frunet-deps")]
    from segmentation_quality_control.utils.model_definition import FR_UNet
    from segmentation_quality_control.utils.notebook_utils import clahe_equalized

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running FR-UNet on {device}", flush=True)
    models = []
    for path in weights:
        model = FR_UNet(num_classes=1, num_channels=3, feature_scale=2, dropout=0.1)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        models.append(model.eval().to(device))

    test_pairs = load_fives_datasets(DEFAULT_ROOT)["test"].pairs
    examples = [
        next(pair for pair in test_pairs if pair[0].stem.endswith(f"_{category}"))
        for category in ("A", "D", "G", "N")
    ]
    output = ROOT / "outputs" / "frunet_examples"
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(examples), 3, figsize=(9, 12), layout="constrained")
    for row, (image_path, mask_path) in zip(axes, examples):
        with Image.open(image_path) as image:
            rgb = np.array(image.convert("RGB"))
        rgb_resized = cv2.resize(rgb, SIZE)
        enhanced = clahe_equalized(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        enhanced = cv2.resize(enhanced, SIZE).astype(np.float32) / 255
        batch = torch.from_numpy(enhanced).permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.inference_mode():
            probabilities = torch.stack([model(batch).sigmoid() for model in models])
            predicted = (probabilities.mean(dim=0)[0, 0] > 0.5).cpu().numpy()
        with Image.open(mask_path) as mask:
            reference = preprocess_mask(mask, SIZE)[0].numpy().astype(bool)

        total_vessels = predicted.sum() + reference.sum()
        dice = 2 * np.count_nonzero(predicted & reference) / total_vessels if total_vessels else 1.0
        Image.fromarray(predicted.astype(np.uint8) * 255).save(output / f"{image_path.stem}_mask.png")
        print(f"{image_path.name}: Dice {dice:.4f}", flush=True)

        row[0].imshow(rgb_resized)
        row[0].set_title(image_path.name)
        row[1].imshow(reference, cmap="gray", vmin=0, vmax=1)
        row[1].set_title("Reference mask")
        row[2].imshow(predicted, cmap="gray", vmin=0, vmax=1)
        row[2].set_title(f"FR-UNet ensemble | Dice {dice:.3f}")
        for axis in row:
            axis.axis("off")

    fig.savefig(output / "comparison.png", dpi=140)
    plt.close(fig)
    print(f"Saved results to {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
