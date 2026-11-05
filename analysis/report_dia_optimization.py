"""Vector figures for the DIA-v3/v4 section of the course report."""

from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.report_figures import CORAL, GOLD, GRAY, GRID, NAVY, OUT, TEAL, save


ROOT = OUT.parents[1]
V3 = ROOT / "results/dia/v3"
V4 = ROOT / "results/dia/v4"
WIDTHS = [8, 16, 24, 32, 40, 48, 56, 64, 72]
CAPS = ["2", "4", "6", "8", "10", "12", "14", "16", "20", "24", "none"]
GAIN_MAP = LinearSegmentedColormap.from_list("dia-gain", [CORAL, "#FAFAF8", TEAL])
GAIN_NORM = TwoSlopeNorm(vmin=-13, vcenter=0, vmax=5)


def v3_branches():
    scores = pd.read_csv(V3 / "summary.csv").set_index("stage")
    assert len(scores) == 7 and np.isclose(scores.loc["DIA0", "positive_f1"], .56336897)
    branches = [
        ("DIA1", "Cutpoint position", GOLD),
        ("DIA2", "Cutpoint count", GOLD),
        ("DIA3", "Logic width", TEAL),
        ("DIA4", "Connection cap", TEAL),
        ("DIA5", "Logic depth", GRAY),
    ]
    fig, ax = plt.subplots(figsize=(8.1, 3.2), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(-.7, 5.1))
    ax.axis("off")
    anchor = FancyBboxPatch((.04, 1.89), .23, 1.17, boxstyle="round,pad=0.02",
                            facecolor="#F1F5F6", edgecolor=NAVY, linewidth=1.0)
    ax.add_patch(anchor)
    ax.text(.143, 2.80, "Shared anchor", ha="center", va="center", weight="bold", fontsize=14)
    ax.text(.143, 2.53, "5 cuts · 32 nodes", ha="center", va="center", fontsize=12.5)
    ax.text(.143, 2.28, "1 layer · no cap", ha="center", va="center", fontsize=12.5)
    ax.text(.143, 2.03, "Positive F1  0.563", ha="center", va="center", fontsize=12.5)
    for i, (stage, label, color) in enumerate(branches):
        y = 4.45 - i * .96
        value = scores.loc[stage, "positive_f1"]
        gain = value - scores.loc["DIA0", "positive_f1"]
        ax.annotate("", xy=(.355, y), xytext=(.30, 2.48),
                    arrowprops={"arrowstyle": "-|>", "color": "#AAB7BD", "lw": 1.0})
        ax.add_patch(FancyBboxPatch((.37, y - .36), .36, .72,
                                    boxstyle="round,pad=0.015", facecolor="white",
                                    edgecolor=color, linewidth=1.2))
        ax.text(.39, y + .17, label, ha="left", va="center", weight="bold", fontsize=13.5)
        ax.text(.39, y - .17, f"F1 {value:.3f}  ({gain:+.3f})", ha="left", va="center", fontsize=12.5)
        ax.plot([.75, .96], [y, y], color=GRID, linewidth=7, solid_capstyle="round")
        ax.plot([.75, .75 + .21 * min(max(gain / .06, 0), 1)], [y, y],
                color=color, linewidth=7, solid_capstyle="round")
    save(fig, "dia_v3_branches.pdf")


def grid(frame, value):
    matrix = frame.assign(fanin=frame.fanin.fillna("none").astype(str)).pivot(
        index="width", columns="fanin", values=value).reindex(index=WIDTHS, columns=CAPS)
    assert matrix.shape == (9, 11) and matrix.notna().all().all()
    return matrix.to_numpy()


def heat_axes(ax, values, cmap, norm, title, show_y=True):
    image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
    ax.set_title(title, fontsize=16)
    tick_positions = (0, 2, 4, 6, 8, 10)
    ax.set_xticks(tick_positions, [CAPS[i] if i < 10 else "∞" for i in tick_positions],
                  fontsize=14)
    if show_y:
        ax.set_yticks(range(len(WIDTHS)), WIDTHS, fontsize=14)
    else:
        ax.set_yticks([])
    ax.set_xticks(np.arange(-.5, len(CAPS), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(WIDTHS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    return image


def v4_heatmaps():
    repeated = pd.read_csv(V4 / "inner_by_repeat.csv")
    mean = pd.read_csv(V4 / "heatmap.csv")
    assert len(repeated) == 396 and len(mean) == 99

    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5.45), layout="constrained")
    for repeat, ax in enumerate(axes.flat):
        values = 100 * grid(repeated[repeated.repeat == repeat], "paired_f1_delta")
        image = heat_axes(ax, values, GAIN_MAP, GAIN_NORM,
                          f"Repeated split {repeat + 1}", show_y=repeat % 2 == 0)
    fig.supylabel("Logic nodes per type", fontsize=14)
    fig.supxlabel("Maximum connections per node (∞ = no cap)", fontsize=14)
    colorbar = fig.colorbar(image, ax=axes, location="right", shrink=.78, pad=.02)
    colorbar.ax.tick_params(labelsize=12)
    colorbar.set_label("Inner positive-F1 gain (percentage points)", size=13)
    save(fig, "dia_v4_repeated_maps.pdf")

    fig, axes = plt.subplots(1, 3, figsize=(8.1, 3.1), layout="constrained")
    gains = 100 * grid(mean, "paired_f1_delta")
    stable = grid(mean, "positive_repeats")
    edges = grid(mean, "used_edges")
    assert np.isfinite(edges).all() and (edges >= 0).all() and edges.max() < 2500
    gain_image = heat_axes(axes[0], gains, GAIN_MAP, GAIN_NORM, "Mean F1 gain")
    stable_map = LinearSegmentedColormap.from_list("dia-stability", ["#F8EEE9", GOLD, TEAL])
    stable_image = heat_axes(axes[1], stable, stable_map, plt.Normalize(0, 4),
                             "Positive splits", show_y=False)
    edge_map = LinearSegmentedColormap.from_list(
        "dia-edges", ["#EEF2F0", "#85B4B6", TEAL, NAVY], N=10)
    edge_image = heat_axes(axes[2], edges, edge_map,
                           BoundaryNorm(np.arange(0, 2750, 250), edge_map.N),
                           "Used connections", show_y=False)
    fig.supxlabel("Maximum connections per node (∞ = no cap)", fontsize=14)
    axes[0].set_yticks((0, 2, 4, 6, 8), (8, 24, 40, 56, 72), fontsize=14)
    axes[0].set_ylabel("Logic nodes per type", fontsize=14)
    for ax, image, ticks, label in (
        (axes[0], gain_image, [-10, -5, 0, 5], "F1 gain (pp)"),
        (axes[1], stable_image, [0, 2, 4], "Positive splits / 4"),
        (axes[2], edge_image, [0, 1000, 2000], "Mean used connections"),
    ):
        colorbar = fig.colorbar(image, ax=ax, location="bottom", shrink=.94,
                                pad=.12, fraction=.07, ticks=ticks)
        colorbar.ax.tick_params(labelsize=12)
        colorbar.set_label(label, size=13)
    save(fig, "dia_v4_mean_stability.pdf")


def v4_outer():
    frame = pd.read_csv(V4 / "outer_metrics.csv")
    order = ["anchor", "cap_only", "grid"]
    grouped = frame.groupby(["stage", "repeat"])[["positive_f1", "used_edges"]].mean()
    overall = frame.groupby("stage")[["positive_f1", "used_edges"]].mean().loc[order]
    assert len(frame) == 180 and np.isclose(overall.loc["grid", "positive_f1"], .60667475)

    fig, (left, right) = plt.subplots(1, 2, figsize=(8.1, 2.85), layout="constrained")
    x = np.arange(3)
    for repeat in range(4):
        row = grouped.xs(repeat, level="repeat").loc[order]
        left.plot(x, row.positive_f1, color=GRAY, alpha=.42, linewidth=1.1,
                  marker="o", markersize=3)
    left.plot(x, overall.positive_f1, color=TEAL, linewidth=2.4, marker="o", markersize=6)
    for pos, value in zip(x, overall.positive_f1):
        left.text(pos, value + .006, f"{value:.3f}", ha="center", color=TEAL, fontsize=9)
    left.set(xticks=x, xticklabels=["Anchor", "Cap only", "2D grid"],
             ylabel="Positive F1", title="Outer-test performance", ylim=(.54, .67))
    left.grid(axis="y")
    bars = right.bar(x, overall.used_edges, width=.57, color=[NAVY, GOLD, TEAL])
    right.bar_label(bars, labels=[f"{value:.0f}" for value in overall.used_edges], padding=3,
                    color=NAVY, fontsize=9)
    right.set(xticks=x, xticklabels=["Anchor", "Cap only", "2D grid"],
              ylabel="Used rule connections", title="Rule complexity", ylim=(0, 1450))
    right.grid(axis="y")
    save(fig, "dia_v4_outer_tradeoff.pdf")


if __name__ == "__main__":
    v3_branches()
    v4_heatmaps()
    v4_outer()
    print("Wrote four DIA optimization figures")
