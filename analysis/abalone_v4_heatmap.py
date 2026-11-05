"""Render Abalone-v4's paired RMSE gain, split stability and rule size."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd


COUNTS = (10, 20, 40, 45, 50, 55, 60, 75, 100)
WIDTHS = (16, 32, 48, 64, 80, 96, 112, 128, 160, 224, 320)
NAVY, TEAL, CORAL, GOLD = '#263F55', '#287F86', '#C65D50', '#C28B37'
plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.size': 10,
    'text.color': NAVY, 'axes.labelcolor': NAVY,
    'xtick.color': NAVY, 'ytick.color': NAVY,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})


def draw(table, output, title, filename, cmap, norm, label):
    fig, ax = plt.subplots(figsize=(12.5, 8.1), layout='constrained')
    values = table.to_numpy()
    image = ax.imshow(values, cmap=cmap, norm=norm, aspect='auto')
    ax.set(title=title, xlabel='Logic nodes per type',
           ylabel='Quantile cutpoints per numeric feature')
    ax.set_xticks(range(len(WIDTHS)), [str(width) for width in WIDTHS], rotation=45)
    ax.set_yticks(range(len(COUNTS)), [str(count) for count in COUNTS])
    ax.set_xticks(np.arange(-.5, len(WIDTHS), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(COUNTS), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.2)
    ax.tick_params(which='minor', bottom=False, left=False)
    for row in range(len(COUNTS)):
        for column in range(len(WIDTHS)):
            red, green, blue, _ = cmap(norm(values[row, column]))
            luminance = .2126 * red + .7152 * green + .0722 * blue
            ax.text(column, row, label(values[row, column]), ha='center', va='center',
                    fontsize=7, color='white' if luminance < .55 else NAVY)
    fig.colorbar(image, ax=ax, shrink=.78, pad=.015)
    fig.savefig(output / filename, dpi=180, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def main(output):
    frame = pd.read_csv(output / 'heatmap.csv')
    assert len(frame) == len(COUNTS) * len(WIDTHS)
    tables = {column: frame.pivot(index='count', columns='width', values=column)
              .reindex(index=COUNTS, columns=WIDTHS)
              for column in ('paired_rmse_gain', 'positive_repeats', 'logical_edges')}
    assert all(table.notna().all().all() for table in tables.values())
    limit = max(.01, float(np.abs(tables['paired_rmse_gain'].to_numpy()).max()))
    draw(tables['paired_rmse_gain'], output,
         'Abalone-v4: paired RMSE gain vs 50 cutpoints / 128 nodes',
         'count_width_gain.png',
         LinearSegmentedColormap.from_list('gain', [CORAL, '#FAFAF8', TEAL]),
         TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
         lambda value: f'{value:+.3f}')
    draw(tables['positive_repeats'], output,
         'Abalone-v4: repeated splits with lower RMSE (out of 4)',
         'count_width_stability.png',
         LinearSegmentedColormap.from_list('stable', ['#FAF2EF', GOLD, TEAL]),
         plt.Normalize(vmin=0, vmax=4), lambda value: f'{value:.0f}/4')
    edges = tables['logical_edges']
    draw(edges, output, 'Abalone-v4: used rule connections',
         'count_width_edges.png',
         LinearSegmentedColormap.from_list('edges', ['#FCF6F4', CORAL]),
         plt.Normalize(vmin=0, vmax=max(1, float(edges.to_numpy().max()))),
         lambda value: f'{value:.0f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
