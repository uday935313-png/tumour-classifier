"""Pictures of the data, made from the training part only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import load, split

NAMES = {0: "Benign", 1: "Malignant"}
COLOURS = {0: "#257de0", 1: "#f47230"}


def plain(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def save_all(folder: Path) -> None:
    folder.mkdir(exist_ok=True)
    x, y = load()
    x, _, y, _ = split(x, y)

    figure, ax = plt.subplots(figsize=(7, 4))
    for value, name in NAMES.items():
        ax.hist(x.loc[y == value, "worst radius"], bins=range(6, 38, 2), alpha=0.65, color=COLOURS[value], label=name,
                edgecolor="white")
    ax.set(title="Malignant tumours are usually larger, but the groups overlap", xlabel="Worst radius", ylabel="Tumours")
    ax.legend(frameon=False)
    plain(ax)
    figure.savefig(folder / "radius.png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    link = x.corrwith(y).abs().sort_values().tail(10)
    figure, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(link.index, link.values, height=0.6, color="#257de0")
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set(title="Measurements most linked to a malignant tumour", xlabel="Strength of the link (correlation, 0 to 1)", xlim=(0, 1))
    plain(ax)
    figure.savefig(folder / "links.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
