"""Evaluate the published FR-UNet weights of Koehler et al. (2024) without training.

The weights were trained on the official FIVES training set at 512 px, with a
different validation split than ours. Preprocessing follows the authors' code.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "checkpoints" / "koehler-frunet"


def load_models(members: list[int], device: str) -> list[torch.nn.Module]:
    sys.path.extend([str(UPSTREAM), str(ROOT / "checkpoints" / "frunet-deps")])
    from segmentation_quality_control.utils.model_definition import FR_UNet

    models = []
    for member in members:
        path = UPSTREAM / "trained" / f"FRUNet_{member}.pth"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = FR_UNet(num_classes=1, num_channels=3, feature_scale=2, dropout=0.1)
        model.load_state_dict(checkpoint["state_dict"])
        models.append(model.eval().to(device))
    return models


def load_image(path: Path) -> torch.Tensor:
    encoded = np.fromfile(path, np.uint8)  # cv2.imread fails on non-ASCII Windows paths
    lab = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(lab[..., 0])
    rgb = cv2.resize(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), (512, 512))
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255


def main() -> None:
    from .evaluation import evaluate_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                        help="One index gives a single model, more give an ensemble.")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.split == "val":
        print("Warning: the authors trained on some of our validation images.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = load_models(args.members, device)

    def predict(image):
        image = image.to(device)
        members = torch.stack([model(image).sigmoid() for model in models])
        mean = members.mean(0)
        return (mean, members.var(0)) if len(models) > 1 else mean

    name = "frunet_ensemble" if len(models) > 1 else f"frunet_{args.members[0]}"
    evaluate_model(predict, name, args.split, load=load_image, limit=args.limit)


if __name__ == "__main__":
    main()
