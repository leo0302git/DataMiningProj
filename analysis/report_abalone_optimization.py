"""Vector figures for the two Abalone structural-optimization rounds."""

from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.report_figures import CORAL, GOLD, GRAY, GRID, NAVY, OUT, TEAL, save


ROOT = OUT.parents[1]
V3 = ROOT / 'results/abalone/v3'
V4 = ROOT / 'results/abalone/v4'
ORIGINAL = ROOT / 'results/abalone/v4_original_anchor'
COUNTS = [10, 20, 40, 45, 50, 55, 60, 75, 100]
WIDTHS = [16, 32, 48, 64, 80, 96, 112, 128, 160, 224, 320]
GAIN_MAP = LinearSegmentedColormap.from_list('abalone-gain', [CORAL, '#FAFAF8', TEAL])
GAIN_NORM = TwoSlopeNorm(vmin=-.035, vcenter=0, vmax=.01)


def branches():
    scores = pd.read_csv(V3 / 'summary.csv').set_index('stage')
    anchor = scores.loc['A0', 'rmse']
    labels = [('A1', 'Cutpoint position', GOLD),
              ('A2', 'Cutpoint count', TEAL),
              ('A3', 'Logic width', TEAL),
              ('A4', 'Connection cap', GOLD),
              ('A5', 'Logic depth', GRAY)]
    fig, ax = plt.subplots(figsize=(8.1, 3.2), layout='constrained')
    ax.set(xlim=(0, 1), ylim=(-.7, 5.1))
    ax.axis('off')
    ax.add_patch(FancyBboxPatch((.04, 1.89), .23, 1.17, boxstyle='round,pad=0.02',
                                facecolor='#F1F5F6', edgecolor=NAVY, linewidth=1))
    for y, message, size, bold in [(2.80, 'Shared anchor', 14, True),
                                   (2.53, '20 cuts · 64 nodes', 12.5, False),
                                   (2.28, '1 layer · no cap', 12.5, False),
                                   (2.03, f'RMSE {anchor:.3f}', 12.5, False)]:
        ax.text(.143, y, message, ha='center', va='center', fontsize=size,
                weight='bold' if bold else 'normal')
    for i, (stage, label, color) in enumerate(labels):
        y = 4.45 - i*.96
        value = scores.loc[stage, 'rmse']
        improvement = anchor-value
        ax.annotate('', xy=(.355, y), xytext=(.30, 2.48),
                    arrowprops={'arrowstyle': '-|>', 'color': '#AAB7BD', 'lw': 1})
        ax.add_patch(FancyBboxPatch((.37, y-.36), .36, .72,
                                    boxstyle='round,pad=0.015', facecolor='white',
                                    edgecolor=color, linewidth=1.2))
        ax.text(.39, y+.17, label, ha='left', va='center', weight='bold', fontsize=13.5)
        ax.text(.39, y-.17, f'RMSE {value:.3f}  ({improvement:+.3f})',
                ha='left', va='center', fontsize=12.5)
        ax.plot([.75, .96], [y, y], color=GRID, linewidth=7, solid_capstyle='round')
        ax.plot([.75, .75+.21*min(max(improvement/.03, 0), 1)], [y, y],
                color=color, linewidth=7, solid_capstyle='round')
    save(fig, 'abalone_v3_branches.pdf')


def matrix(frame, column):
    table = frame.pivot(index='count', columns='width', values=column).reindex(
        index=COUNTS, columns=WIDTHS)
    assert table.shape == (9, 11) and table.notna().all().all()
    return table.to_numpy()


def heat_axes(ax, values, cmap, norm, title, show_y=True):
    image = ax.imshow(values, cmap=cmap, norm=norm, aspect='auto', interpolation='none')
    ax.set_title(title, fontsize=15)
    ax.set_xticks((0, 2, 4, 6, 8, 10), (16, 48, 80, 112, 160, 320), fontsize=12)
    if show_y:
        ax.set_yticks((0, 2, 4, 6, 8), (10, 40, 50, 60, 100), fontsize=12)
    else:
        ax.set_yticks([])
    ax.set_xticks(np.arange(-.5, len(WIDTHS), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(COUNTS), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=.6)
    ax.tick_params(which='minor', bottom=False, left=False)
    return image


def heatmaps():
    repeated = pd.read_csv(V4 / 'inner_by_repeat.csv')
    mean = pd.read_csv(V4 / 'heatmap.csv')
    assert len(repeated) == 396 and len(mean) == 99
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5.3), layout='constrained')
    for repeat, ax in enumerate(axes.flat):
        image = heat_axes(ax, matrix(repeated[repeated.repeat == repeat], 'paired_rmse_gain'),
                          GAIN_MAP, GAIN_NORM, f'Repeated split {repeat+1}',
                          show_y=repeat % 2 == 0)
    fig.supylabel('Quantile cutpoints per numeric feature', fontsize=13)
    fig.supxlabel('Logic nodes per type', fontsize=13)
    colorbar = fig.colorbar(image, ax=axes, location='right', shrink=.78, pad=.02,
                            extend='min')
    colorbar.ax.tick_params(labelsize=11)
    colorbar.set_label('Inner RMSE improvement (Rings)', size=12)
    save(fig, 'abalone_v4_repeated_maps.pdf')

    fig, axes = plt.subplots(1, 3, figsize=(8.1, 3.05), layout='constrained')
    gain = heat_axes(axes[0], matrix(mean, 'paired_rmse_gain'), GAIN_MAP,
                     GAIN_NORM, 'Mean RMSE gain')
    stable_map = LinearSegmentedColormap.from_list('abalone-stable', ['#F8EEE9', GOLD, TEAL])
    stable = heat_axes(axes[1], matrix(mean, 'positive_repeats'), stable_map,
                       plt.Normalize(0, 4), 'Positive splits', show_y=False)
    edge_map = LinearSegmentedColormap.from_list(
        'abalone-edges', ['#EEF2F0', '#85B4B6', TEAL, NAVY], N=10)
    edges = heat_axes(axes[2], matrix(mean, 'logical_edges'), edge_map,
                      BoundaryNorm(np.arange(0, 2750, 250), edge_map.N),
                      'Used connections', show_y=False)
    axes[0].set_ylabel('Cutpoints per feature', fontsize=12)
    fig.supxlabel('Logic nodes per type', fontsize=13)
    for ax, image, ticks, label in (
        (axes[0], gain, [-.03, -.01, .01], 'RMSE gain (Rings)'),
        (axes[1], stable, [0, 2, 4], 'Positive splits / 4'),
        (axes[2], edges, [0, 1000, 2000], 'Mean used connections'),
    ):
        bar = fig.colorbar(image, ax=ax, location='bottom', shrink=.94,
                           pad=.12, fraction=.07, ticks=ticks,
                           extend='min' if ax is axes[0] else 'neither')
        bar.ax.tick_params(labelsize=10)
        bar.set_label(label, size=11)
    save(fig, 'abalone_v4_mean_stability.pdf')


def outer_tradeoff():
    original = pd.read_csv(ORIGINAL / 'outer_metrics.csv')
    frame = pd.read_csv(V4 / 'outer_by_repeat.csv')
    overall = pd.read_csv(V4 / 'summary.csv').set_index('stage')
    assert len(original) == 60 and len(frame) == 16
    original_repeat = original.groupby('repeat')[['rmse', 'logical_edges']].mean()
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.1, 2.8), layout='constrained')
    x = np.arange(3)
    for repeat in range(4):
        row = frame[frame.repeat == repeat].set_index('stage')
        values = [original_repeat.loc[repeat, 'rmse'], row.loc['anchor', 'rmse'],
                  row.loc['grid', 'rmse']]
        left.plot(x, values, color=GRAY, alpha=.43, linewidth=1.1,
                  marker='o', markersize=3)
    rmse = [original.rmse.mean(), overall.loc['anchor', 'rmse'],
            overall.loc['grid', 'rmse']]
    edges = [original.logical_edges.mean(), overall.loc['anchor', 'logical_edges'],
             overall.loc['grid', 'logical_edges']]
    left.plot(x, rmse, color=TEAL, linewidth=2.4, marker='o', markersize=6)
    for pos, value in zip(x, rmse):
        left.text(pos, value+.003, f'{value:.3f}', ha='center', color=TEAL, fontsize=10)
    labels = ['Initial', 'First round', 'Second round']
    left.set(xticks=x, xticklabels=labels, ylabel='Outer-test RMSE (Rings)',
             title='Twenty held-out folds', xlim=(-.18, 2.18), ylim=(2.13, 2.21))
    left.grid(axis='y')
    bars = right.bar(x, edges, width=.57, color=[NAVY, TEAL, CORAL])
    right.bar_label(bars, labels=[f'{v:.0f}' for v in edges],
                    padding=3, color=NAVY, fontsize=10)
    right.set(xticks=x, xticklabels=labels, ylabel='Used rule connections',
              title='Rule complexity', ylim=(0, 1550))
    right.grid(axis='y')
    save(fig, 'abalone_v4_outer_tradeoff.pdf')


if __name__ == '__main__':
    branches()
    heatmaps()
    outer_tradeoff()
    print('Wrote four Abalone optimization figures')
