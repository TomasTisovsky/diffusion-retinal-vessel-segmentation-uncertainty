import cv2
import numpy as np
import torch
from PIL import Image


DEFAULT_SIZE = (512, 512)


def preprocess_image(
    image: Image.Image | np.ndarray,
    size: tuple[int, int] = DEFAULT_SIZE,
) -> torch.Tensor:
    """Apply CLAHE and gamma 0.7 to green, returning float32 (1, H, W)."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    green = np.array(image.convert("RGB").getchannel("G"))
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green)
    corrected = (enhanced.astype(np.float32) / 255.0) ** 0.7
    resized = Image.fromarray(corrected).resize(size, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(resized)).unsqueeze(0)


def preprocess_mask(
    mask: Image.Image | np.ndarray,
    size: tuple[int, int] = DEFAULT_SIZE,
) -> torch.Tensor:
    """Resize a binary mask to (width, height) and return float32 (1, H, W)."""
    if isinstance(mask, np.ndarray):
        mask = Image.fromarray(mask)

    mask = mask.convert("L")
    values = set(np.unique(np.asarray(mask)))
    if not (values <= {0, 1} or values <= {0, 255}):
        raise ValueError("Expected a binary mask with values 0/1 or 0/255.")

    resized = mask.resize(size, Image.Resampling.NEAREST)
    pixels = (np.asarray(resized) > 0).astype(np.float32)
    return torch.from_numpy(pixels).unsqueeze(0)
