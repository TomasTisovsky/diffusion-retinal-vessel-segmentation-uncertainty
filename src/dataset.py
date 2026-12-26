import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .preprocessing import DEFAULT_SIZE, preprocess_image, preprocess_mask


DEFAULT_ROOT = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "FIVES A Fundus Image Dataset for AI-based Vessel Segmentation"
)

SPLIT_FILE = Path(__file__).resolve().parents[1] / "data" / "manifests" / "split.csv"
CACHE = Path(__file__).resolve().parents[1] / "data" / "processed"


def _find_pairs(root: Path, split: str) -> list[tuple[Path, Path]]:
    image_dir = root / split / "Original"
    mask_dir = root / split / "Ground truth"

    for directory in (image_dir, mask_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing FIVES directory: {directory}")

    images = {path.name: path for path in image_dir.glob("*.png")}
    masks = {path.name: path for path in mask_dir.glob("*.png")}
    missing_masks = sorted(images.keys() - masks.keys())
    missing_images = sorted(masks.keys() - images.keys())
    if missing_masks or missing_images:
        raise ValueError(
            f"Unpaired files in FIVES {split}: "
            f"missing masks for {missing_masks}, missing images for {missing_images}"
        )
    if not images:
        raise ValueError(f"No PNG images found in {image_dir}")

    return [(images[name], masks[name]) for name in sorted(images)]


def augment(image: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Apply the same random quarter turn and flip to an image and its mask."""
    turns = int(torch.randint(4, ()))
    image, mask = image.rot90(turns, (-2, -1)), mask.rot90(turns, (-2, -1))
    if torch.rand(()) < 0.5:
        image, mask = image.flip(-1), mask.flip(-1)
    return image, mask


def random_crop(image: Tensor, mask: Tensor, crop: int) -> tuple[Tensor, Tensor]:
    height, width = mask.shape[-2:]
    top = int(torch.randint(height - crop + 1, ()))
    left = int(torch.randint(width - crop + 1, ()))
    window = (..., slice(top, top + crop), slice(left, left + crop))
    return image[window], mask[window]


class FivesDataset(Dataset):
    """Load preprocessed image-mask pairs, from data/processed when available.

    kind "input" is the preprocessed green channel, "rgb" the colour image.
    """

    def __init__(
        self,
        pairs: list[tuple[Path, Path]],
        size: tuple[int, int] = DEFAULT_SIZE,
        kind: str = "input",
    ) -> None:
        if kind not in ("input", "rgb"):
            raise ValueError("kind must be 'input' or 'rgb'.")
        self.pairs = tuple(pairs)
        self.size = size
        self.kind = kind
        self.training = False
        self.crop: int | None = None
        self._memory: list[tuple[Tensor, Tensor]] | None = None

    def __len__(self) -> int:
        return len(self.pairs)

    def for_training(self, crop: int | None = None) -> "FivesDataset":
        """Turn on augmentation and optional random crops."""
        self.training, self.crop = True, crop
        return self

    def preload(self) -> "FivesDataset":
        """Keep all pairs in memory as uint8."""
        with ThreadPoolExecutor(8) as pool:
            self._memory = list(pool.map(self._load, range(len(self))))
        return self

    def _load(self, index: int) -> tuple[Tensor, Tensor]:
        image_path, mask_path = self.pairs[index]
        folder = CACHE / str(self.size[0]) / image_path.parents[1].name
        cached = folder / self.kind / image_path.name
        if self.size[0] == self.size[1] and cached.is_file():
            with Image.open(cached) as image:
                pixels = torch.from_numpy(np.array(image))
            with Image.open(folder / "mask" / image_path.name) as mask:
                target = torch.from_numpy(np.array(mask))
            pixels = pixels[None] if pixels.ndim == 2 else pixels.permute(2, 0, 1)
            return pixels.contiguous(), target[None]

        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size:
                raise ValueError(
                    f"Size mismatch for {image_path.name}: "
                    f"image {image.size}, mask {mask.size}"
                )
            if self.kind == "input":
                pixels = (preprocess_image(image, self.size) * 255).round().byte()
            else:
                small = image.convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
                pixels = torch.from_numpy(np.array(small)).permute(2, 0, 1).contiguous()
            return pixels, (preprocess_mask(mask, self.size) * 255).byte()

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image, mask = self._memory[index] if self._memory else self._load(index)
        if self.crop:
            image, mask = random_crop(image, mask, self.crop)
        if self.training:
            image, mask = augment(image, mask)
        return image.float() / 255, (mask > 0).float()


def load_fives_datasets(
    root: str | Path = DEFAULT_ROOT,
    *,
    size: tuple[int, int] = DEFAULT_SIZE,
    kind: str = "input",
    split_file: Path | None = SPLIT_FILE,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, FivesDataset]:
    """Return train, val and the official test set.

    The subsets come from split_file (see make_split.py). With split_file=None the
    official training set is split at random, as in the first U-Net experiment.
    The target size is (width, height).
    """
    if len(size) != 2 or any(dimension <= 0 for dimension in size):
        raise ValueError("size must contain a positive width and height.")

    root = Path(root).resolve()
    official = {split: _find_pairs(root, split) for split in ("train", "test")}
    if split_file is not None:
        subsets = {"train": [], "val": [], "test": []}
        by_name = {(s, image.name): (image, mask)
                   for s, pairs in official.items() for image, mask in pairs}
        with Path(split_file).open(newline="") as file:
            for row in csv.DictReader(file):
                if row["subset"] in subsets:
                    pair = by_name[row["official_split"], row["image"]]
                    subsets[row["subset"]].append(pair)
    else:
        if not 0 < val_fraction < 1:
            raise ValueError("val_fraction must be between 0 and 1.")
        train_pairs = official["train"]
        val_count = round(len(train_pairs) * val_fraction)
        if not 0 < val_count < len(train_pairs):
            raise ValueError("val_fraction must leave at least one pair in each split.")
        Random(seed).shuffle(train_pairs)
        subsets = {
            "train": train_pairs[val_count:],
            "val": train_pairs[:val_count],
            "test": official["test"],
        }
    return {name: FivesDataset(pairs, size, kind) for name, pairs in subsets.items()}
