from pathlib import Path 
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

project_root = Path(__file__).resolve().parents[1]
# Create the EDA output directory.
output_dir = project_root / "outputs" / "EDA"
output_dir.mkdir(parents=True, exist_ok=True)

fives_dir = project_root / "data" / "raw" / "FIVES A Fundus Image Dataset for AI-based Vessel Segmentation"
train_images_dir = fives_dir / "train" / "Original"

if not train_images_dir.is_dir():
    raise FileNotFoundError(f"Priečinok neexistuje: {train_images_dir}")

train_images = sorted(train_images_dir.glob("*.png"))
print(f"Počet tréningových snímok: {len(train_images)}")

image_path = train_images[0]
mask_path = fives_dir / "train" / "Ground truth" / image_path.name

with Image.open(image_path) as image, Image.open(mask_path) as mask:
    print(f"Snímka: {image_path.name}")
    print(f"Rozmery snímky: {image.size}")
    print(f"Rozmery masky: {mask.size}")
    print(f"Rozmery sa zhodujú: {image.size == mask.size}")

    fig, (ax_image, ax_mask, ax_overlay) = plt.subplots(1, 3, figsize=(15, 5))

    ax_image.imshow(image)
    ax_image.set_title("Fundus image")
    ax_image.axis("off")

    ax_mask.imshow(mask, cmap="gray", interpolation="nearest")
    ax_mask.set_title("Vessel mask")
    ax_mask.axis("off")

    mask_pixels = np.asarray(mask.convert("L"))
    values, counts = np.unique(mask_pixels, return_counts=True)

    for value, count in zip(values, counts):
       print(f"Pixel value {value}: {count} pixels")
    vessel_pixels = mask_pixels > 0

    ax_overlay.imshow(image)
    ax_overlay.imshow(
        vessel_pixels,
        cmap="autumn",
        vmin=0,
        vmax=1,
        alpha=vessel_pixels.astype(float) * 0.5,
        interpolation="nearest",
    )
    ax_overlay.set_title("Fundus image with mask overlay")
    ax_overlay.axis("off")

    # Save the fundus image, mask, and overlay.
    fig.tight_layout()
    fig.savefig(output_dir / f"{image_path.stem}_overlay.png", dpi=150)
    plt.close(fig)

     # Select a 512 × 512 region in the original image.
    region = (768, 768, 1280, 1280)
    width, height = image.size
    fundus = image.convert("RGB")
    binary_mask = mask.convert("L")

    comparison_fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for column, factor in enumerate((1, 2, 4)):
        # Resize the full image and map the region to the new coordinates.
        size = (width // factor, height // factor)
        scaled_region = tuple(coordinate // factor for coordinate in region)

        resized_image = fundus.resize(size, Image.Resampling.BILINEAR)
        resized_mask = binary_mask.resize(size, Image.Resampling.NEAREST)

        axes[0, column].imshow(resized_image.crop(scaled_region), interpolation="nearest")
        axes[0, column].set_title(f"Fundus image ({size[0]} × {size[1]})")
        axes[0, column].axis("off")

        axes[1, column].imshow(
            resized_mask.crop(scaled_region),
            cmap="gray", vmin=0, vmax=255, interpolation="nearest",
        )
        axes[1, column].set_title(f"Vessel mask ({size[0]} × {size[1]})")
        axes[1, column].axis("off")

    # Save the comparison without opening a window.
    comparison_fig.tight_layout()
    comparison_path = output_dir / f"{image_path.stem}_resolution_comparison.png"
    comparison_fig.savefig(comparison_path, dpi=150)
    plt.close(comparison_fig)
    print(f"Resolution comparison saved to: {comparison_path}")


train_masks_dir = fives_dir / "train" / "Ground truth"
vessel_percentages = []
empty_mask_names = []

for image_path in train_images:
    mask_path = train_masks_dir / image_path.name

    with Image.open(mask_path) as mask:
        mask_pixels = np.asarray(mask.convert("L"))

    invalid_pixels = (mask_pixels != 0) & (mask_pixels != 255)
    if np.any(invalid_pixels):
        raise ValueError(f"Neočakávané hodnoty v maske: {mask_path.name}")

    vessel_count = np.count_nonzero(mask_pixels == 255)

    # Record masks with no annotated vessel pixels.
    if vessel_count == 0:
        empty_mask_names.append(image_path.name)

    vessel_percent = 100 * vessel_count / mask_pixels.size

    vessel_percentages.append(vessel_percent)

# Count masks with no annotated vessel pixels.
empty_mask_count = len(empty_mask_names)
print(f"Empty training masks: {empty_mask_count} / {len(vessel_percentages)}")
for name in empty_mask_names:
    print(f"Empty mask: {name}")

# Plot one vessel percentage per training image.
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(vessel_percentages, bins=20, edgecolor="black")
ax.set_title("Vessel pixel distribution in FIVES training images")
ax.set_xlabel("Annotated vessel pixels (% of full image)")
ax.set_ylabel("Number of training images")

fig.tight_layout()
# Save the histogram of vessel coverage.
fig.tight_layout()
fig.savefig(output_dir / "train_vessel_distribution.png", dpi=150)
plt.close(fig)

# Summarize the distribution across all training images.
q1, median, q3 = np.percentile(vessel_percentages, [25, 50, 75])

print(f"Median vessel coverage: {median:.2f}%")
print(f"Middle 50% of training images: {q1:.2f}% to {q3:.2f}%")

