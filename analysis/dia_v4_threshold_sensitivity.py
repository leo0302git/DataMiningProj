"""Apply inner-selected decision thresholds to the saved DIA-v4 RRL outputs."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import dia_v4
from experiments.dia_v4_baselines import best_threshold
from experiments.run_dia_baselines import evaluate


V4 = ROOT / 'results/dia/v4'
OUTPUT = V4 / 'rrl_threshold_sensitivity'


def predictions(setting, split, seed, design_hash):
    spec = dia_v4.core.job_spec(setting, split, seed, design_hash)
    directory = dia_v4.core.job_dir(V4, spec)
    if not dia_v4.core.completed(directory):
        raise RuntimeError(f'Incomplete RRL job: {directory}')
    return pd.read_csv(directory / 'predictions.csv')


def main():
    design = json.loads((V4 / 'design.json').read_text())
    splits = json.loads((V4 / 'splits.json').read_text())
    selection = json.loads((V4 / 'selection.json').read_text())
    design_hash = hashlib.sha256((V4 / 'design.json').read_bytes()).hexdigest()
    thresholds, rows = [], []
    for repeat, fold in dia_v4.GROUPS:
        group = dia_v4.split_key(repeat, fold)
        for stage, setting in (('anchor', design['base']),
                               ('grid', selection[group]['grid'])):
            labels, scores = [], []
            for part in range(3):
                split = f'inner_{group}_{part}'
                for seed in design['model_seeds']:
                    frame = predictions(setting, split, seed, design_hash)
                    assert set(frame['index']) == set(splits[split]['eval'])
                    labels.append(frame['y_true'].to_numpy())
                    scores.append(frame['positive_probability'].to_numpy())
            threshold, inner_f1, inner_std = best_threshold(labels, scores)
            thresholds.append(dict(stage=stage, repeat=repeat, fold=fold,
                                   threshold=threshold, inner_positive_f1=inner_f1,
                                   inner_f1_std=inner_std))
            for seed in design['model_seeds']:
                frame = predictions(setting, f'outer_{group}', seed, design_hash)
                assert set(frame['index']) == set(splits[f'outer_{group}']['eval'])
                truth = frame['y_true'].to_numpy()
                score = frame['positive_probability'].to_numpy()
                for method, cutoff in (('default', .5), ('inner_tuned', threshold)):
                    predicted = (score >= cutoff).astype(int)
                    rows.append(dict(stage=stage, repeat=repeat, fold=fold, seed=seed,
                                     method=method, threshold=cutoff,
                                     **evaluate(truth, predicted, score)))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(thresholds).to_csv(OUTPUT / 'inner_thresholds.csv', index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / 'fold_metrics.csv', index=False)
    summary = frame.groupby(['stage', 'method']).agg(
        positive_f1=('positive_f1', 'mean'), macro_f1=('macro_f1', 'mean'),
        balanced_accuracy=('balanced_accuracy', 'mean'),
        accuracy=('accuracy', 'mean'),
        precision=('positive_precision', 'mean'),
        recall=('positive_recall', 'mean'))
    reference = pd.read_csv(V4 / 'summary.csv').set_index('stage')
    for stage in ('anchor', 'grid'):
        assert np.isclose(summary.loc[(stage, 'default'), 'positive_f1'],
                          reference.loc[stage, 'positive_f1'])
    summary.to_csv(OUTPUT / 'summary.csv')
    print(summary.round(4).to_string())


if __name__ == '__main__':
    main()
