"""Plot completed DIA-v4 inner grids, one map per outer-fold group."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np


WIDTHS = (8, 16, 24, 32, 40, 48, 56, 64, 72)
CAPS = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, None)
NAVY, TEAL, CORAL = '#263F55', '#287F86', '#C65D50'
plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.size': 10,
    'text.color': NAVY, 'axes.labelcolor': NAVY,
    'xtick.color': NAVY, 'ytick.color': NAVY,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})


def read_grids(output, groups):
    scores = defaultdict(lambda: defaultdict(list))
    for path in (output / 'jobs').glob('*/result.json'):
        result = json.loads(path.read_text())
        split = result['split']
        if not split.startswith('inner_'):
            continue
        group = '_'.join(split.split('_')[1:3])
        if group in groups:
            setting = result['setting']
            scores[group][(setting['width'], setting['fanin'])].append(
                result['metrics']['positive_f1'])

    grids = {}
    for group in groups:
        cells = scores[group]
        if len(cells) != len(WIDTHS) * len(CAPS) or any(
                len(cells[(width, cap)]) != 9 for width in WIDTHS for cap in CAPS):
            raise ValueError(f'{group} does not have a complete 99 × 9 inner grid')
        anchor = np.mean(cells[(32, None)])
        grid = np.array([[100 * (np.mean(cells[(width, cap)]) - anchor)
                          for cap in CAPS] for width in WIDTHS])
        assert np.isclose(grid[WIDTHS.index(32), CAPS.index(None)], 0)
        grids[group] = grid
    return grids


def draw_grid(ax, grid, norm, cmap, title, annotate):
    image = ax.imshow(grid, norm=norm, cmap=cmap, aspect='auto')
    ax.set(title=title, xlabel='Maximum connections per node',
           ylabel='Logic nodes per type')
    ax.set_xticks(range(len(CAPS)),
                  ['No cap' if cap is None else str(cap) for cap in CAPS], rotation=45)
    ax.set_yticks(range(len(WIDTHS)), [str(width) for width in WIDTHS])
    ax.set_xticks(np.arange(-.5, len(CAPS), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(WIDTHS), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.1)
    ax.tick_params(which='minor', bottom=False, left=False)
    if annotate:
        for row in range(len(WIDTHS)):
            for column in range(len(CAPS)):
                value = grid[row, column]
                color = 'white' if norm(value) < .18 or norm(value) > .82 else NAVY
                ax.text(column, row, f'{value:+.1f}', ha='center', va='center',
                        color=color, fontsize=8)
    return image


def main(output, groups):
    grids = read_grids(output, groups)
    seeds = json.loads((output / 'design.json').read_text())['split_seeds']
    values = np.stack(list(grids.values()))
    norm = TwoSlopeNorm(vmin=min(-1, np.floor(values.min())), vcenter=0,
                        vmax=max(1, np.ceil(values.max())))
    cmap = LinearSegmentedColormap.from_list('paired_gain',
                                             [CORAL, '#FAFAF8', TEAL])
    destination = output / 'group_heatmaps'
    destination.mkdir(exist_ok=True)

    for group, grid in grids.items():
        repeat, fold = map(int, (group.split('_')[0][1:], group.split('_')[1][1:]))
        title = f'Repeat {repeat + 1}, fold {fold + 1} (split seed {seeds[repeat]})'
        fig, ax = plt.subplots(figsize=(10, 6.6), layout='constrained')
        image = draw_grid(ax, grid, norm, cmap, title, annotate=True)
        fig.colorbar(image, ax=ax, label='Positive F1 gain vs 32 / no cap (pp)')
        fig.savefig(destination / f'{group}.png', dpi=170,
                    bbox_inches='tight', pad_inches=.08)
        plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(19, 16), layout='constrained')
    for ax, (group, grid) in zip(axes.flat, grids.items()):
        repeat, fold = map(int, (group.split('_')[0][1:], group.split('_')[1][1:]))
        image = draw_grid(ax, grid, norm, cmap,
                          f'Repeat {repeat + 1} · fold {fold + 1}', annotate=False)
    fig.colorbar(image, ax=axes, label='Positive F1 gain vs 32 / no cap (pp)',
                 shrink=.7)
    fig.savefig(destination / 'nine_groups_overview.png', dpi=170,
                bbox_inches='tight', pad_inches=.08)
    plt.close(fig)
    print(f'Wrote {len(grids)} group heatmaps and overview to {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('groups', nargs='+')
    args = parser.parse_args()
    main(args.output, args.groups)
