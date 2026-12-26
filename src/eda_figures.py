"""Draw the FIVES exploratory analysis from the results of eda_measure.py."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .dataset import DEFAULT_ROOT
from .eda_measure import OUTPUT, ROOT
from .vessel_geometry import field_of_view

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
DISEASES = ["Normal", "AMD", "DR", "Glaucoma"]
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e7e7e7", "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "medium", "legend.frameon": False,
})


def save(figure, name):
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"{name}.{suffix}", dpi=200)
    plt.close(figure)


def quality(data):
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True, layout="constrained")
    for axis, (column, title) in zip(axes, [("IC", "Poor illumination or colour"),
                                            ("blur", "Blur"), ("LC", "Low contrast")]):
        for offset, split, colour in ((-0.19, "train", BLUE), (0.19, "test", ORANGE)):
            part = data[data.split == split]
            share = [100 * (1 - part[part.disease == d][column]).mean() for d in DISEASES]
            bars = axis.bar(np.arange(4) + offset, share, 0.34, color=colour, label=split)
            axis.bar_label(bars, fmt="%.0f", padding=2, fontsize=8, color=MUTED)
        axis.set_xticks(range(4), DISEASES)
        axis.set_title(title)
    axes[0].set_ylabel("Images rated insufficient (%)")
    axes[0].legend(title=None, loc="upper left")
    save(figure, "01_quality")


def boxes(axis, groups, labels, colour=BLUE):
    drawn = axis.boxplot(groups, widths=0.5, patch_artist=True, tick_labels=labels, showfliers=False,
                         medianprops={"color": INK, "linewidth": 1.6})
    for box in drawn["boxes"]:
        box.set(facecolor="#cce3fd", edgecolor=colour)
    for part in drawn["whiskers"] + drawn["caps"]:
        part.set_color(colour)


def anatomy(data):
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.4), layout="constrained")
    for axis, (column, title) in zip(axes, [
            ("vessel_pct_fov", "Vessel area (% of retina)"), ("branch_points", "Branch points per image"),
            ("median_width", "Median vessel width (px)"), ("median_contrast", "Median local contrast")]):
        boxes(axis, [data[data.disease == d][column].dropna() for d in DISEASES], DISEASES)
        axis.set_title(title)
    save(figure, "02_vessels_by_disease")


def width_and_contrast(values):
    width, contrast, _ = values.T
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    left.hist(width, bins=np.arange(1, 42, 2), weights=np.full(len(width), 100 / len(width)),
              color=BLUE, edgecolor="white", linewidth=1)
    left.set(xlabel="Vessel width (px at 2048 × 2048)", ylabel="Vessel length (%)")
    left.set_title("Distribution of vessel width")
    edges = np.array([1, 4, 6, 8, 10, 13, 16, 20, 25, 32])
    centres, low, middle, high = [], [], [], []
    for a, b in zip(edges, edges[1:]):
        part = contrast[(width >= a) & (width < b) & np.isfinite(contrast)]
        q = np.percentile(part, [25, 50, 75])
        centres.append((a + b) / 2)
        low.append(q[0]); middle.append(q[1]); high.append(q[2])
    right.fill_between(centres, low, high, color="#cce3fd", linewidth=0, label="Middle 50 %")
    right.plot(centres, middle, color=BLUE, linewidth=2, marker="o", markersize=5, label="Median")
    right.set(xlabel="Vessel width (px at 2048 × 2048)", ylabel="Local contrast", ylim=(0, None))
    right.set_title("Thin vessels have lower contrast")
    right.legend(loc="upper left")
    save(figure, "03_width_and_contrast")
    print("contrast by width", dict(zip(np.round(centres, 1), np.round(middle, 3))))


def resolution(data):
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    thin = [100 * data[f"kept_{s}_w0"].dropna() for s in (1024, 512)]
    boxes(left, thin, ["1024 × 1024", "512 × 512"])
    left.set_ylabel("Thin vessel length kept (%)")
    left.set_title("Vessels narrower than 5 px after resizing")
    boxes(right, [data[f"components_{s}"] for s in (2048, 1024, 512)], ["2048", "1024", "512"])
    right.set_ylabel("Separate parts in the mask")
    right.set_title("Breaks in the vessel network")
    save(figure, "04_resolution_loss")


def repeated_eyes():
    def read(split, name, folder="Original"):
        pixels = np.array(Image.open(DEFAULT_ROOT / split / folder / name).convert("RGB").resize((700, 700)))
        pixels[~field_of_view(pixels)] = 0  # hides the text left in the image corner
        return pixels

    def mask(split, name):
        return np.asarray(Image.open(DEFAULT_ROOT / split / "Ground truth" / name).convert("L")) > 0

    figure, axes = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
    a, b = mask("train", "39_A.png"), mask("train", "132_A.png")
    difference = np.full((*a.shape, 3), 255, np.uint8)
    difference[a & b] = (194, 194, 194)
    difference[a & ~b] = (37, 125, 224)
    difference[~a & b] = (244, 114, 48)
    panels = [
        (read("train", "39_A.png"), "39_A and 132_A: identical photograph"),
        (difference, "Their masks: grey both, blue 39_A, orange 132_A"),
        (read("train", "392_G.png"), "392_G, labelled glaucoma"),
        (read("train", "80_A.png"), "80_A, official training set"),
        (read("test", "21_A.png"), "21_A, official test set"),
        (read("train", "480_N.png"), "480_N, same eye as 392_G, labelled normal"),
    ]
    for axis, (pixels, title) in zip(axes.ravel(), panels):
        axis.imshow(pixels)
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    save(figure, "05_repeated_eyes")

    scores = []
    with (ROOT / "data/manifests/same_eye_pairs.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["identical"] == "True":
                a, b = mask(row["split_a"], row["image_a"]), mask(row["split_b"], row["image_b"])
                scores.append(2 * (a & b).sum() / (a.sum() + b.sum()))
                print(row["image_a"], row["image_b"], f"mask Dice {scores[-1]:.4f}")
    print(f"mean Dice between two masks of one photograph: {np.mean(scores):.4f}")


def main() -> None:
    data = pd.read_csv(OUTPUT / "images.csv")
    quality(data)
    anatomy(data)
    width_and_contrast(np.load(OUTPUT / "vessels.npz")["values"])
    resolution(data)
    repeated_eyes()


if __name__ == "__main__":
    main()
