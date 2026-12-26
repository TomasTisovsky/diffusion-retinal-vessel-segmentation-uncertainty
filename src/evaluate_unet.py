import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import load_fives_datasets
from .train_unet import evaluate
from .unet import UNet


DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "unet.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained FIVES U-Net.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = UNet()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    dataset = load_fives_datasets()[args.split]
    batches = DataLoader(dataset, batch_size=1, shuffle=False)
    print(
        f"Evaluating {args.checkpoint.name} from epoch {checkpoint['epoch']} "
        f"on {args.split} ({len(dataset)} images) using {device}.",
        flush=True,
    )
    dice, sensitivity = evaluate(model, batches, device)
    print(f"Mean Dice:        {dice:.4f}")
    print(f"Mean sensitivity: {sensitivity:.4f}")


if __name__ == "__main__":
    main()
