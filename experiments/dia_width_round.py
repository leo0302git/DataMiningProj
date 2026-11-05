"""DIA D5: only the number of RRL AND/OR nodes changes."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
from sklearn.model_selection import StratifiedKFold
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.dia_cutpoint_round import ANCHOR, DATA, INFO, SEEDS, digest, fit_score
from experiments.dia_cutpoint_count_round import previous_choice
from experiments.dia_fanin_round import selected_cap, selected_count
from experiments.dia_nlaf_round import NLAF, selected_nlaf
from rrl.utils import read_csv


WIDTHS = (16, 32, 64)


def run(outer_folds, epochs, first, second, third, fourth, output):
    if not 1 <= outer_folds <= 5 or epochs < 1:
        raise ValueError('outer_folds must be 1..5 and epochs must be positive')
    old_design = json.loads((fourth / 'design.json').read_text())
    if old_design['outer_folds'] != outer_folds or old_design['anchor']['epochs'] != epochs:
        raise ValueError('D4 and D5 must use the same fold count and training budget')
    anchor = json.loads(ANCHOR.read_text())['config']
    anchor['epochs'] = epochs
    choices = {
        str(fold): dict(strategy=previous_choice(first / f'fold_{fold}_inner.csv'),
                        count=selected_count(second / f'fold_{fold}_inner.csv'),
                        cap=selected_cap(third / f'fold_{fold}_inner.csv'),
                        nlaf=selected_nlaf(fourth / f'fold_{fold}_inner.csv'))
        for fold in range(outer_folds)}
    design = dict(round='D5 number of AND and OR rule nodes', anchor=anchor,
                  widths=list(WIDTHS), seeds=list(SEEDS),
                  previous_design_sha256=digest(fourth / 'design.json'),
                  previous_inner_sha256={str(fold): digest(fourth / f'fold_{fold}_inner.csv')
                                         for fold in range(outer_folds)},
                  previous_choices=choices, outer_folds=outer_folds,
                  selection='highest mean inner positive F1; tie: fewer hard edges, then narrower',
                  data_sha256=digest(DATA), info_sha256=digest(INFO))
    output.mkdir(parents=True, exist_ok=True)
    design_path = output / 'design.json'
    if design_path.exists() and json.loads(design_path.read_text()) != design:
        raise ValueError(f'Existing design differs: {design_path}')
    design_path.write_text(json.dumps(design, ensure_ascii=False, indent=2) + '\n')

    X, y, f, _ = read_csv(DATA, INFO)
    labels = y.iloc[:, 0].to_numpy()
    outer = StratifiedKFold(5, shuffle=True, random_state=0)
    inner_all, outer_all = [], []
    for outer_fold, (train_outer, test_outer) in enumerate(outer.split(X, labels)):
        if outer_fold >= outer_folds:
            break
        inner_path = output / f'fold_{outer_fold}_inner.csv'
        outer_path = output / f'fold_{outer_fold}_outer.csv'
        if inner_path.exists() and outer_path.exists():
            inner_all.append(pd.read_csv(inner_path))
            outer_all.append(pd.read_csv(outer_path))
            print(f'fold {outer_fold}: reused completed records', flush=True)
            continue
        choice = choices[str(outer_fold)]
        cap = None if choice['cap'] == 'none' else int(choice['cap'])
        params = NLAF[choice['nlaf']]
        base = dict(anchor, threshold=choice['strategy'],
                    alpha=params[0], beta=params[1], gamma=params[2])
        rows = []
        inner = StratifiedKFold(3, shuffle=True, random_state=100 + outer_fold)
        for inner_fold, (train_pos, valid_pos) in enumerate(inner.split(
                train_outer, labels[train_outer])):
            for seed in SEEDS:
                for width in WIDTHS:
                    config = dict(base, structure=f'{choice["count"]}@{width}')
                    result, _, _, _ = fit_score(
                        X, y, f, train_outer[train_pos], train_outer[valid_pos],
                        config, seed, max_fanin=cap)
                    rows.append(dict(outer_fold=outer_fold, inner_fold=inner_fold,
                                     seed=seed, strategy=choice['strategy'],
                                     count=choice['count'], cap=choice['cap'],
                                     nlaf=choice['nlaf'], width=width, **result))
            print(f'fold {outer_fold}: inner {inner_fold + 1}/3', flush=True)
        inner_frame = pd.DataFrame(rows)
        inner_frame.to_csv(inner_path, index=False, float_format='%.10g')
        ranking = inner_frame.groupby('width').agg(
            f1=('positive_f1', 'mean'), edges=('hard_edges_all_nodes', 'mean'))
        ranking['width_order'] = ranking.index
        selected = int(ranking.sort_values(
            ['f1', 'edges', 'width_order'], ascending=[False, True, True]).index[0])

        rows = []
        for seed in SEEDS:
            for width in dict.fromkeys((32, selected)):
                config = dict(base, structure=f'{choice["count"]}@{width}')
                rules = output / f'fold_{outer_fold}_width_{width}_seed_{seed}_rules.txt'
                result, truth, predicted, probability = fit_score(
                    X, y, f, train_outer, test_outer, config, seed,
                    rules_path=rules, max_fanin=cap)
                rows.append(dict(outer_fold=outer_fold, seed=seed,
                                 strategy=choice['strategy'], count=choice['count'],
                                 cap=choice['cap'], nlaf=choice['nlaf'],
                                 width=width, selected_width=selected, **result))
                pd.DataFrame(dict(index=test_outer, y_true=truth, y_pred=predicted,
                                  positive_probability=probability)).to_csv(
                    output / f'fold_{outer_fold}_width_{width}_seed_{seed}_predictions.csv',
                    index=False, float_format='%.10g')
        outer_frame = pd.DataFrame(rows)
        outer_frame.to_csv(outer_path, index=False, float_format='%.10g')
        inner_all.append(inner_frame)
        outer_all.append(outer_frame)
        print(f'fold {outer_fold}: selected width {selected}; '
              f'inner F1 {ranking.loc[selected, "f1"]:.4f}', flush=True)

    inner_frame = pd.concat(inner_all, ignore_index=True)
    outer_frame = pd.concat(outer_all, ignore_index=True)
    inner_frame.to_csv(output / 'inner_all.csv', index=False, float_format='%.10g')
    outer_frame.to_csv(output / 'outer_all.csv', index=False, float_format='%.10g')
    print(inner_frame.groupby('width')[['positive_f1', 'pr_auc',
          'hard_edges_all_nodes']].mean().round(4))
    print(outer_frame.groupby('width')[['positive_f1', 'macro_f1',
          'pr_auc', 'used_edges']].agg(['mean', 'std']).round(4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--outer-folds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=160)
    parser.add_argument('--first', type=Path,
                        default=ROOT / 'results/dia/structural/d1_cutpoints')
    parser.add_argument('--second', type=Path,
                        default=ROOT / 'results/dia/structural/d2_cut_count')
    parser.add_argument('--third', type=Path,
                        default=ROOT / 'results/dia/structural/d3_fanin')
    parser.add_argument('--fourth', type=Path,
                        default=ROOT / 'results/dia/structural/d4_nlaf')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'results/dia/structural/d5_width')
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.outer_folds, args.epochs, args.first, args.second, args.third,
        args.fourth, args.output)
