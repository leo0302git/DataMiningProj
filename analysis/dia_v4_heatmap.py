"""Render DIA-v4's paired-gain, split-consistency and rule-size maps."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd


WIDTHS = (8, 16, 24, 32, 40, 48, 56, 64, 72)
CAPS = ('2', '4', '6', '8', '10', '12', '14', '16', '20', '24', 'none')
NAVY, TEAL, CORAL, GOLD = '#263F55', '#287F86', '#C65D50', '#C28B37'
plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.size': 10,
    'text.color': NAVY, 'axes.labelcolor': NAVY,
    'xtick.color': NAVY, 'ytick.color': NAVY,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})


def main(output):
    frame = pd.read_csv(output / 'heatmap.csv')
    frame['fanin'] = frame.fanin.astype(str)
    assert len(frame) == len(WIDTHS) * len(CAPS)
    tables = {column: frame.pivot(index='width', columns='fanin', values=column)
              .reindex(index=WIDTHS, columns=CAPS)
              for column in ('paired_f1_delta', 'positive_repeats', 'used_edges')}
    assert all(table.notna().all().all() for table in tables.values())
    gain = 100 * tables['paired_f1_delta']
    stability = tables['positive_repeats']
    limit = max(1, float(np.abs(gain.to_numpy()).max()))
    gain_cmap = LinearSegmentedColormap.from_list('gain', [CORAL, '#FAFAF8', TEAL])
    stable_cmap = LinearSegmentedColormap.from_list('stable', ['#FAF2EF', GOLD, TEAL])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), layout='constrained')
    fig.suptitle('DIA-v4: width × connection cap', fontsize=13, fontweight='bold')
    fig.supxlabel('Paired inner validation · 4 repeated 5-fold splits · 3 training seeds',
                 fontsize=10)
    panels = (
        (gain, 'Positive F1 gain vs 32 / no cap (pp)', gain_cmap,
         TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), lambda value: f'{value:+.1f}'),
        (stability, 'Splits with positive gain (out of 4)', stable_cmap,
         plt.Normalize(vmin=0, vmax=4), lambda value: f'{value:.0f}/4'),
    )
    for ax, (values, title, cmap, norm, label) in zip(axes, panels):
        ax.imshow(values.to_numpy(), cmap=cmap, norm=norm, aspect='auto')
        ax.set(title=title, xlabel='Maximum connections per node',
               ylabel='Logic nodes per type')
        ax.set_xticks(range(len(CAPS)),
                      ['No cap' if cap == 'none' else cap for cap in CAPS], rotation=45)
        ax.set_yticks(range(len(WIDTHS)), [str(width) for width in WIDTHS])
        ax.set_xticks(np.arange(-.5, len(CAPS), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(WIDTHS), 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=1.4)
        ax.tick_params(which='minor', bottom=False, left=False)
        for row in range(len(WIDTHS)):
            for column in range(len(CAPS)):
                value = values.iloc[row, column]
                strong = (abs(value) > .55 * limit if values is gain else value >= 4)
                ax.text(column, row, label(value), ha='center', va='center',
                        color='white' if strong else NAVY, fontsize=8)
    fig.savefig(output / 'width_fanin_gain_stability.png', dpi=180,
                bbox_inches='tight', pad_inches=.08)
    plt.close(fig)

    edges = tables['used_edges']
    fig, ax = plt.subplots(figsize=(8, 6.3), layout='constrained')
    ax.imshow(edges.to_numpy(), cmap=LinearSegmentedColormap.from_list(
        'edges', ['#FCF6F4', CORAL]), aspect='auto')
    ax.set(title='DIA-v4: used rule connections', xlabel='Maximum connections per node',
           ylabel='Logic nodes per type')
    ax.set_xticks(range(len(CAPS)),
                  ['No cap' if cap == 'none' else cap for cap in CAPS], rotation=45)
    ax.set_yticks(range(len(WIDTHS)), [str(width) for width in WIDTHS])
    for row in range(len(WIDTHS)):
        for column in range(len(CAPS)):
            ax.text(column, row, f'{edges.iloc[row, column]:.0f}',
                    ha='center', va='center', fontsize=8,
                    color='white' if edges.iloc[row, column] > edges.to_numpy().max() * .62
                    else NAVY)
    fig.savefig(output / 'width_fanin_edges.png', dpi=180,
                bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
