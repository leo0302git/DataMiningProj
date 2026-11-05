"""Evaluate the first-round Abalone anchor on the second-round outer splits."""

import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import abalone_v3 as core
from experiments import abalone_v4 as grid


OUTPUT = ROOT / 'results/abalone/v4_original_anchor'


def main():
    original = json.loads((grid.OUTPUT / 'design.json').read_text())
    splits = json.loads((grid.OUTPUT / 'splits.json').read_text())
    assert len(grid.GROUPS) == 20 and len(grid.MODEL_SEEDS) == 3
    assert core.BASE == dict(position='quantile', count=20, width=64,
                             fanin=None, depth=1)
    assert original['train'] == core.TRAIN
    assert core.digest(core.DATA) == original['data_sha256']
    assert original['split_sha256'] == hashlib.sha256(
        core.canonical(splits).encode()).hexdigest()
    for repeat, fold in grid.GROUPS:
        group = grid.split_key(repeat, fold)
        outer = splits[f'outer_{group}']
        assert not set(outer['train']).intersection(outer['eval'])

    design = dict(name='Abalone first-round anchor on second-round outer splits',
                  base=core.BASE, train=original['train'], seeds=grid.MODEL_SEEDS,
                  data_sha256=original['data_sha256'],
                  split_sha256=original['split_sha256'],
                  source_sha256=original['source_sha256'],
                  reference_design_sha256=core.digest(grid.OUTPUT / 'design.json'))
    design = json.loads(core.canonical(design))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, value in [('design.json', design), ('splits.json', splits)]:
        path = OUTPUT / name
        if path.exists() and json.loads(path.read_text()) != value:
            raise ValueError(f'Existing {path} belongs to another experiment')
        if not path.exists():
            core.write_json(path, value)
    design_hash = core.digest(OUTPUT / 'design.json')
    specs = [core.job_spec(core.BASE, f'outer_{grid.split_key(repeat, fold)}',
                           seed, design_hash)
             for repeat, fold in grid.GROUPS for seed in grid.MODEL_SEEDS]
    grid.run_jobs(OUTPUT, specs, 'original anchor on repeated outer folds',
                  workers=8, max_attempts=3)

    rows = []
    for repeat, fold in grid.GROUPS:
        group = grid.split_key(repeat, fold)
        for seed in grid.MODEL_SEEDS:
            result = grid.result_for(OUTPUT, core.BASE, f'outer_{group}', seed,
                                     design_hash)
            rows.append(dict(repeat=repeat, fold=fold, seed=seed,
                             **result['metrics']))
    frame = pd.DataFrame(rows).sort_values(['repeat', 'fold', 'seed'])
    assert len(frame) == 60 and not frame[['repeat', 'fold', 'seed']].duplicated().any()
    frame.to_csv(OUTPUT / 'outer_metrics.csv', index=False)

    reference = pd.read_csv(grid.OUTPUT / 'outer_metrics.csv')
    reference = reference[reference.stage.isin(['anchor', 'grid'])]
    paired = frame.merge(reference, on=['repeat', 'fold', 'seed'],
                         suffixes=('_original', '_second'), validate='one_to_many')
    assert len(paired) == 120 and set(paired.stage) == {'anchor', 'grid'}
    paired['rmse_gain'] = paired.rmse_original - paired.rmse_second
    paired['mae_gain'] = paired.mae_original - paired.mae_second
    paired.to_csv(OUTPUT / 'paired_comparison.csv', index=False)
    summary = paired.groupby('stage').agg(
        original_rmse=('rmse_original', 'mean'),
        second_rmse=('rmse_second', 'mean'),
        rmse_gain=('rmse_gain', 'mean'),
        original_mae=('mae_original', 'mean'),
        second_mae=('mae_second', 'mean'),
        mae_gain=('mae_gain', 'mean'))
    summary.to_csv(OUTPUT / 'summary.csv')
    print(summary.to_string())


if __name__ == '__main__':
    main()
