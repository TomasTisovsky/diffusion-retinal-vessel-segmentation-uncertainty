import argparse
from pathlib import Path

import torch

from .evaluation import evaluate_model
from .unet import UNet


DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "unet.pt"


def load_unet(path: Path) -> tuple[UNet, dict]:
    """Load a U-Net checkpoint, including the first one saved without a config."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint.get("config", {"model": "unet", "channels": 16, "size": 512})
    model = UNet(config["channels"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained FIVES U-Net at 2048 px.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_unet(args.checkpoint)
    model.to(device)
    evaluate_model(lambda image: model(image.to(device)).sigmoid(), args.checkpoint.stem,
                   args.split, size=config["size"], limit=args.limit)


if __name__ == "__main__":
    main()
