from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np
from PIL import Image


# Cesta sa odvodzuje od umiestnenia tohto Python súboru.
ROOT = Path(__file__).resolve().parent
DATASET = (
    ROOT
    / "data"
    / "raw"
    / "FIVES A Fundus Image Dataset for AI-based Vessel Segmentation"
)

SPLIT = "train"  # Možno zmeniť na "test".
INDEX = 0       # Index obrazu, ktorý chceme zobraziť.


def find_pairs(split):
    image_dir = DATASET / split / "Original"
    mask_dir = DATASET / split / "Ground truth"

    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f"Chýbajú priečinky datasetu: {DATASET / split}")

    images = {p.name: p for p in image_dir.glob("*.png")}
    masks = {p.name: p for p in mask_dir.glob("*.png")}

    if not images:
        raise ValueError(f"Nenašli sa obrazy v {image_dir}")

    if images.keys() != masks.keys():
        raise ValueError(
            f"Obrazy bez masky: {sorted(images.keys() - masks.keys())}\n"
            f"Masky bez obrazu: {sorted(masks.keys() - images.keys())}"
        )

    return [(images[name], masks[name]) for name in sorted(images)]


def load_pair(image_path, mask_path):
    with Image.open(image_path) as image:
        image = np.array(image.convert("RGB"))

    with Image.open(mask_path) as mask:
        mask = np.array(mask.convert("L"))

    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Rozmery nesedia: obraz {image.shape}, maska {mask.shape}"
        )

    values = np.unique(mask)
    print(f"Hodnoty masky: {values}")

    # Očakávame binárnu masku: pozadie 0, cievy 1 alebo 255.
    if not (set(values) <= {0, 1} or set(values) <= {0, 255}):
        raise ValueError("Maska nemá očakávané binárne hodnoty.")

    return image, mask > 0


class FivesViewer:
    def __init__(self, pairs, split):
        self.pairs = pairs
        self.split = split
        self.index = 0

        self.fig, self.axes = plt.subplots(1, 3, figsize=(15, 6))
        self.fig.subplots_adjust(bottom=0.18, top=0.88)

        for ax in self.axes:
            ax.axis("off")

        self.axes[0].set_title("Pôvodný obraz")
        self.axes[1].set_title("Maska ciev")
        self.axes[2].set_title("Prekrytie ciev")

        # Umiestnenie tlačidiel: [ľavý okraj, spodok, šírka, výška].
        previous_ax = self.fig.add_axes([0.32, 0.04, 0.16, 0.07])
        next_ax = self.fig.add_axes([0.52, 0.04, 0.16, 0.07])

        self.previous_button = Button(previous_ax, "Predchádzajúci")
        self.next_button = Button(next_ax, "Ďalší")

        self.previous_button.on_clicked(self.previous_image)
        self.next_button.on_clicked(self.next_image)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        self.artists = None
        self.update()

    def update(self):
        image_path, mask_path = self.pairs[self.index]
        image, vessel_mask = load_pair(image_path, mask_path)

        overlay = image.astype(np.float32) / 255.0
        overlay[vessel_mask] = (
            0.5 * overlay[vessel_mask]
            + 0.5 * np.array([1.0, 0.0, 0.0])
        )

        if self.artists is None:
            self.artists = [
                self.axes[0].imshow(image),
                self.axes[1].imshow(
                    vessel_mask, cmap="gray", vmin=0, vmax=1
                ),
                self.axes[2].imshow(overlay),
            ]
        else:
            for artist, data in zip(
                self.artists, [image, vessel_mask, overlay]
            ):
                artist.set_data(data)

                # Prispôsobenie osí aj pri odlišných rozmeroch.
                height, width = data.shape[:2]
                artist.set_extent(
                    (-0.5, width - 0.5, height - 0.5, -0.5)
                )
                artist.axes.set_xlim(-0.5, width - 0.5)
                artist.axes.set_ylim(height - 0.5, -0.5)

        self.fig.suptitle(
            f"FIVES / {self.split} / {image_path.name} "
            f"— {self.index + 1}/{len(self.pairs)}"
        )
        self.fig.canvas.draw_idle()

    def previous_image(self, event=None):
        self.index = (self.index - 1) % len(self.pairs)
        self.update()

    def next_image(self, event=None):
        self.index = (self.index + 1) % len(self.pairs)
        self.update()

    def on_key(self, event):
        if event.key == "left":
            self.previous_image()
        elif event.key == "right":
            self.next_image()


if __name__ == "__main__":
    # Šípky použijeme na prepínanie obrazov namiesto navigácie toolbaru.
    plt.rcParams["keymap.back"] = []
    plt.rcParams["keymap.forward"] = []

    pairs = find_pairs(SPLIT)
    print(f"FIVES / {SPLIT}: {len(pairs)} dvojíc")

    viewer = FivesViewer(pairs, SPLIT)
    plt.show()