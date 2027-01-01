"""Draw the figures from the results of analyse_uncertainty.py."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from .analyse_uncertainty import DIFFUSION, EDGES, EVALUATION, OUTPUT
from .dataset import load_fives_datasets
from .eda_figures import BLUE, INK, MUTED, ORANGE

SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#eef5fe", "#8dbdf7", BLUE, "#0b3a75"])
TITLES = {"width": "Vessel width (px)", "contrast": "Local contrast",
          "distance": "Distance to branching (px)"}


def save(figure, name):
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT / f"{name}.{suffix}", dpi=200)
    plt.close(figure)


def labels(key):
    edges = EDGES[key]
    return [f"< {b:g}" if i == 0 else f"≥ {a:g}" if np.isinf(b) else f"{a:g}–{b:g}"
            for i, (a, b) in enumerate(zip(edges, edges[1:]))]


def models():
    data = pd.read_csv(OUTPUT / "model_comparison.csv")
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True, layout="constrained")
    for axis, (metric, title) in zip(axes, [("dice", "Dice"), ("cldice", "clDice"),
                                            ("centreline_recall_w0", "Recall of vessels < 5 px")]):
        part = data[data.metric == metric]
        y = np.arange(len(part))[::-1]
        axis.axvline(0, color=INK, linewidth=1)
        axis.errorbar(part.difference, y, xerr=[part.difference - part.low, part.high - part.difference],
                      fmt="o", color=BLUE, markersize=7, linewidth=2)
        for value, high, row in zip(part.difference, part.high, y):
            axis.annotate(f"+{value:.3f}", (value, row), (0, 8), textcoords="offset points",
                          ha="center", fontsize=8.5)
        axis.set_yticks(y, [f"vs {name}" for name in part.other])
        axis.set(title=title, ylim=(-0.5, len(part) - 0.3), xlim=(-0.1 * part.high.max(), 1.12 * part.high.max()))
        axis.locator_params(axis="x", nbins=4)
        axis.grid(axis="x")
        axis.grid(visible=False, axis="y")
    figure.supxlabel("Diffusion minus the other model (mean difference, 95 % CI)", fontsize=10, color=MUTED)
    save(figure, "01_model_differences")


def properties():
    data = pd.read_csv(OUTPUT / "by_property.csv")
    figure, axes = plt.subplots(2, 3, figsize=(12, 5.6), sharey="row", layout="constrained")
    for column, key in enumerate(EDGES):
        for row, (value, colour, scale) in enumerate([("variance", BLUE, 1), ("missed", ORANGE, 100)]):
            part = data[(data.property == key) & (data.value == value)]
            axis, x = axes[row, column], np.arange(len(part))
            axis.errorbar(x, scale * part["mean"], fmt="o-", color=colour, linewidth=2, markersize=6,
                          yerr=scale * np.stack([part["mean"] - part.low, part.high - part["mean"]]))
            axis.set_xticks(x, labels(key), fontsize=8)
            axis.set_ylim(bottom=0)
        axes[0, column].set_title(TITLES[key])
    axes[0, 0].set_ylabel("Uncertainty (variance)")
    axes[1, 0].set_ylabel("Missed centreline (%)")
    save(figure, "02_uncertainty_by_vessel_property")


def heatmap():
    values = pd.read_csv(OUTPUT / "width_contrast_grid.csv").to_numpy()
    figure, axis = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
    image = axis.imshow(values, cmap=SEQUENTIAL, vmin=0, aspect="auto")
    for (row, column), value in np.ndenumerate(values):
        axis.text(column, row, "–" if np.isnan(value) else f"{value:.3f}", ha="center", va="center",
                  fontsize=8.5, color="white" if value > 0.55 * np.nanmax(values) else INK)
    axis.set_xticks(range(values.shape[1]), labels("contrast"))
    axis.set_yticks(range(values.shape[0]), labels("width"))
    axis.set(xlabel="Local contrast", ylabel="Vessel width (px)")
    axis.grid(visible=False)
    axis.spines[:].set_visible(False)
    figure.colorbar(image, label="Mean variance on the centreline").outline.set_visible(False)
    save(figure, "03_width_and_contrast")


def image_level():
    data = pd.read_csv(OUTPUT / "images.csv")
    figure, axis = plt.subplots(figsize=(5.6, 4), layout="constrained")
    for good, colour, name in ((True, BLUE, "Good quality"), (False, ORANGE, "Insufficient quality")):
        part = data[data.good_quality == good]
        axis.scatter(part.centreline_variance, part.dice, s=34, color=colour, edgecolor="white",
                     linewidth=0.8, label=f"{name} ({len(part)})")
    axis.set(xlabel="Mean variance on reference centrelines", ylabel="Dice")
    axis.legend(loc="lower left")
    save(figure, "04_uncertainty_and_dice")


def examples():
    data = pd.read_csv(OUTPUT / "images.csv").sort_values("dice").reset_index(drop=True)
    paths = {image.stem: (image, mask) for image, mask in load_fives_datasets(size=(512, 512))["test"].pairs}
    figure, axes = plt.subplots(3, 4, figsize=(10.6, 8), layout="constrained")
    for row, share in zip(axes, (0.9, 0.5, 0.1)):
        chosen = data.iloc[round(share * (len(data) - 1))]
        image, mask = (Image.open(p) for p in paths[chosen.image])
        reference = np.asarray(mask.convert("L").resize((512, 512), Image.Resampling.NEAREST)) > 0
        folder = EVALUATION / f"{DIFFUSION}_test" / "probability"
        prediction = np.asarray(Image.open(folder / f"{chosen.image}.png")) > 127
        variance = np.load(folder / f"{chosen.image}_uncertainty.npy").astype(np.float32)
        errors = np.ones((512, 512, 3))
        for region, colour in ((prediction & reference, "#b5b5b5"), (prediction & ~reference, ORANGE),
                               (~prediction & reference, BLUE)):
            errors[region] = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        row[0].imshow(image.convert("RGB").resize((512, 512)))
        row[1].imshow(~reference, cmap="gray", vmin=0, vmax=1)
        row[2].imshow(errors)
        shown = row[3].imshow(variance, cmap=SEQUENTIAL, vmin=0, vmax=0.25)
        row[0].set_ylabel(f"{chosen.image}\nDice {chosen.dice:.3f}", color=INK)
    for axis, title in zip(axes[0], ("Photograph", "Reference", "Prediction", "Uncertainty (variance)")):
        axis.set_title(title)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(visible=False)
        axis.spines[:].set_visible(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#b5b5b5", ORANGE, BLUE)]
    figure.legend(handles, ["correct vessel", "false vessel", "missed vessel"], ncols=3, fontsize=9,
                  loc="outside lower center", handlelength=1)
    figure.colorbar(shown, ax=axes, shrink=0.5, aspect=30, pad=0.01).outline.set_visible(False)
    save(figure, "05_examples")


if __name__ == "__main__":
    for draw in (models, properties, heatmap, image_level, examples):
        draw()
    print(f"Figures saved to {OUTPUT}")
