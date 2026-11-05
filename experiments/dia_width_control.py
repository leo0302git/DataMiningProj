"""Outer-fold diagnostic for D5's predeclared 16-node comparator.

This does not participate in model selection: D5 selects width using inner folds.
"""

import json
from pathlib import Path
import sys

import pandas as pd
from sklearn.model_selection import StratifiedKFold
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.dia_cutpoint_round import ANCHOR, DATA, INFO, SEEDS, digest, fit_score
from rrl.utils import read_csv


def main():
    output = ROOT / 'results/dia/structural/d5_width_control'
    previous = ROOT / 'results/dia/structural/d5_width'
    design = json.loads((previous / 'design.json').read_text())
    if design['outer_folds'] != 5 or 16 not in design['widths']:
        raise ValueError('Requires completed five-fold D5 with width 16 candidate')
    anchor = json.loads(ANCHOR.read_text())['config']
    from experiments.dia_nlaf_round import NLAF

    record = dict(round='D5 prespecified width-16 outer diagnostic',
                  source_design_sha256=digest(previous / 'design.json'),
                  source_inner_sha256={str(fold): digest(previous / f'fold_{fold}_inner.csv')
                                       for fold in range(5)},
                  width=16, seeds=list(SEEDS), used_for_selection=False)
    output.mkdir(parents=True, exist_ok=True)
    design_path = output / 'design.json'
    if design_path.exists() and json.loads(design_path.read_text()) != record:
        raise ValueError('Existing diagnostic design differs')
    design_path.write_text(json.dumps(record, indent=2) + '\n')

    X, y, f, _ = read_csv(DATA, INFO)
    labels = y.iloc[:, 0].to_numpy()
    rows = []
    outer = StratifiedKFold(5, shuffle=True, random_state=0)
    for fold, (train, test) in enumerate(outer.split(X, labels)):
        choice = design['previous_choices'][str(fold)]
        cap = None if choice['cap'] == 'none' else int(choice['cap'])
        alpha, beta, gamma = NLAF[choice['nlaf']]
        config = dict(anchor, threshold=choice['strategy'],
                      structure=f'{choice["count"]}@16',
                      alpha=alpha, beta=beta, gamma=gamma)
        for seed in SEEDS:
            rules = output / f'fold_{fold}_seed_{seed}_rules.txt'
            result, truth, predicted, probability = fit_score(
                X, y, f, train, test, config, seed, rules_path=rules,
                max_fanin=cap)
            rows.append(dict(outer_fold=fold, seed=seed, **choice,
                             width=16, **result))
            pd.DataFrame(dict(index=test, y_true=truth, y_pred=predicted,
                              positive_probability=probability)).to_csv(
                output / f'fold_{fold}_seed_{seed}_predictions.csv',
                index=False, float_format='%.10g')
        print(f'fold {fold}: width-16 diagnostic complete', flush=True)
    pd.DataFrame(rows).to_csv(output / 'outer_all.csv', index=False,
                              float_format='%.10g')


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
