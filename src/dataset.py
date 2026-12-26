from pathlib import Path
from random import Random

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


class FivesDataset(Dataset):
    """Load and preprocess one original image-mask pair at a time."""

    def __init__(
        self,
        pairs: list[tuple[Path, Path]],
        size: tuple[int, int] = DEFAULT_SIZE,
    ) -> None:
        self.pairs = tuple(pairs)
        self.size = size

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size:
                raise ValueError(
                    f"Size mismatch for {image_path.name}: "
                    f"image {image.size}, mask {mask.size}"
                )
            image_tensor = preprocess_image(image, self.size)
            return image_tensor, preprocess_mask(mask, self.size)


def load_fives_datasets(
    root: str | Path = DEFAULT_ROOT,
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
    size: tuple[int, int] = DEFAULT_SIZE,
) -> dict[str, FivesDataset]:
    """Split official train reproducibly and return train, val and official test.

    The target size is (width, height). Files are opened when items are requested.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1.")
    if len(size) != 2 or any(dimension <= 0 for dimension in size):
        raise ValueError("size must contain a positive width and height.")

    root = Path(root).resolve()
    train_pairs = _find_pairs(root, "train")
    val_count = round(len(train_pairs) * val_fraction)
    if not 0 < val_count < len(train_pairs):
        raise ValueError("val_fraction must leave at least one pair in each split.")

    Random(seed).shuffle(train_pairs)
    return {
        "train": FivesDataset(train_pairs[val_count:], size),
        "val": FivesDataset(train_pairs[:val_count], size),
        "test": FivesDataset(_find_pairs(root, "test"), size),
    }
