"""Plot the tested width × fan-in slice of DIA-v3's joint inner grid."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/dia/v3/joint_inner.csv"
OUTPUT = ROOT / "results/dia/v3/width_fanin_interaction.png"
NAVY, TEAL, CORAL, GOLD = "#263F55", "#287F86", "#C65D50", "#C28B37"
WIDTHS, CAPS = [24, 32, 48, 64], [0, 8, 12]

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def main():
    data = pd.read_csv(SOURCE)
    settings = pd.DataFrame(data.setting.map(json.loads).tolist())
    data = pd.concat([data, settings], axis=1)
    data["fanin"] = data.fanin.fillna(0).astype(int)
    selected = data[(data.group == "full") & (data.position == "random")
                    & (data["count"] == 5) & (data.depth == 1)]
    assert len(selected) == len(WIDTHS) * len(CAPS), "The expected grid is incomplete"
    f1 = selected.pivot(index="width", columns="fanin", values="positive_f1")
    edges = selected.pivot(index="width", columns="fanin", values="used_edges")
    f1, edges = (table.reindex(index=WIDTHS, columns=CAPS) for table in (f1, edges))
    assert f1.notna().all().all() and edges.notna().all().all()
    gain = 100 * (f1 - f1.loc[32, 0])  # F1 percentage points versus the same inner splits.

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), layout="constrained")
    fig.suptitle("DIA-v3: logic width × connection cap", fontsize=12, fontweight="bold")
    fig.supxlabel("Full-data inner CV · random cut points · 5 thresholds · 1 layer · 3 folds × 2 seeds",
                 fontsize=9, color=NAVY)
    panels = [
        (gain, "Positive F1 gain (pp)",
         LinearSegmentedColormap.from_list("gain", ["#F4F7F6", TEAL]), 0, 5,
         lambda value: f"{value:+.1f}"),
        (edges, "Used rule connections",
         LinearSegmentedColormap.from_list("edges", ["#FCF6F4", CORAL]), 300, 2200,
         lambda value: f"{value:,.0f}"),
    ]
    for ax, (values, title, cmap, low, high, label) in zip(axes, panels):
        ax.imshow(values.to_numpy(), cmap=cmap, vmin=low, vmax=high, aspect="auto")
        ax.set(title=title, xlabel="Maximum connections per node",
               ylabel="Logic nodes per type")
        ax.set_xticks(range(len(CAPS)), ["No cap", "8", "12"])
        ax.set_yticks(range(len(WIDTHS)), [str(width) for width in WIDTHS])
        ax.set_xticks(np.arange(-.5, len(CAPS), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(WIDTHS), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for row in range(len(WIDTHS)):
            for column in range(len(CAPS)):
                value = values.iloc[row, column]
                dark = (value - low) / (high - low) > .62
                ax.text(column, row, label(value), ha="center", va="center",
                        color="white" if dark else NAVY, fontweight="bold", fontsize=10)
        ax.add_patch(Rectangle((-.48, .52), .96, .96, fill=False,
                               edgecolor=GOLD, linewidth=2.4))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=220, bbox_inches="tight", pad_inches=.1)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
