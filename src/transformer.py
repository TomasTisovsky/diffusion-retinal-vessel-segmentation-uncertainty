"""Vessel segmentation models with a pretrained Mix Vision Transformer encoder.

Weights are pretrained on ImageNet and fine-tuned on FIVES.
"""
import argparse
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
from torch import Tensor, nn


class TransformerSegmenter(nn.Module):
    """segformer: original light decoder, predicts at 1/4 of the input size.
    mit_unet: the same encoder with a U-Net decoder, for thin vessels.
    """

    def __init__(self, architecture: str = "segformer", encoder: str = "mit_b0",
                 pretrained: bool = True) -> None:
        super().__init__()
        builder = {"segformer": smp.Segformer, "mit_unet": smp.Unet}[architecture]
        self.network = builder(encoder, encoder_weights="imagenet" if pretrained else None,
                               in_channels=3, classes=1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[:, None, None])

    def forward(self, image: Tensor) -> Tensor:
        return self.network((image - self.mean) / self.std)


def main() -> None:
    from .evaluation import evaluate_model
    from .train_unet import ROOT, fit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--architecture", choices=("segformer", "mit_unet"), default="segformer")
    parser.add_argument("--encoder", default="mit_b0")
    parser.add_argument("--run")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run = args.run or f"{args.architecture}_{args.encoder}_{args.size}"
    if args.action == "train":
        config = {"model": "transformer", "architecture": args.architecture, "encoder": args.encoder}
        fit(TransformerSegmenter(args.architecture, args.encoder), run, config, size=args.size,
            kind="rgb", epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.learning_rate, smoke=args.smoke, resume=args.resume)
        return
    path = Path(ROOT) / "checkpoints" / f"{run}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TransformerSegmenter(config["architecture"], config["encoder"], pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to(device)
    evaluate_model(lambda image: model(image.to(device)).sigmoid(), run, args.split,
                   size=config["size"], kind="rgb", limit=args.limit)


if __name__ == "__main__":
    main()
