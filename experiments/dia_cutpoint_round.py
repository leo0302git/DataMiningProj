"""Paired, one-object DIA experiment: positions of RRL's fixed candidate cuts."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.rrl.optimize_dia import evaluate, fit_model, probabilities, rule_complexity
from rrl.utils import read_csv


STRATEGIES = ('random', 'quantile', 'supervised')
SEEDS = (314, 2718)
DATA = ROOT / 'models/rrl/dataset/dia.data'
INFO = ROOT / 'models/rrl/dataset/dia.info'
ANCHOR = ROOT / 'results/dia/rrl_optimized/final_config.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cut_diagnostics(model, train_loader):
    layer = model.net.layer_list[0]
    X = train_loader.dataset.tensors[0][:, layer.disc_num:]
    cuts = layer.cl.detach().cpu().numpy()
    values = X.numpy()
    fractions = (values[:, None, :] > cuts[None, :, :]).mean(axis=0)
    unique = np.array([len(np.unique(cuts[:, j])) for j in range(cuts.shape[1])])
    return {
        'cut_unique_fraction': float(unique.sum() / cuts.size),
        'condition_occupied_fraction': float(((fractions > .05) & (fractions < .95)).mean()),
    }


def fit_score(X, y, f, train, valid, config, seed, rules_path=None, max_fanin=None):
    model, encoder, train_loader, valid_loader = fit_model(
        X, y, f, train, valid, config, seed, paired_initialization=True,
        max_fanin=max_fanin)
    y_true, y_pred, probability = probabilities(model, valid_loader)
    row = evaluate(y_true, y_pred, probability)
    row.update(cut_diagnostics(model, train_loader))
    row['hard_edges_all_nodes'] = int(model.edge_penalty().item())
    row['max_node_fanin'] = max(
        int((part.W > .5).sum(0).max().item())
        for layer in model.net.layer_list[1:-1]
        for part in (layer.con_layer, layer.dis_layer))
    if max_fanin is not None and row['max_node_fanin'] > max_fanin:
        raise AssertionError('Projected logical node exceeds its fan-in limit')
    _, hard_logits = model.predict(valid_loader, binarized=True)
    _, ordinary_logits = model.predict(valid_loader)
    row['hard_logit_max_delta'] = float(np.max(np.abs(hard_logits - ordinary_logits)))
    if rules_path is not None:
        row['rule_count'], row['used_edges'] = rule_complexity(
            model, encoder, train_loader, rules_path)
    del model
    gc.collect()
    return row, y_true, y_pred, probability


def run(outer_folds, epochs, output):
    if not 1 <= outer_folds <= 5 or epochs < 1:
        raise ValueError('outer_folds must be 1..5 and epochs must be positive')
    anchor_record = json.loads(ANCHOR.read_text())
    anchor = anchor_record['config'].copy()
    anchor['epochs'] = epochs
    design = {
        'round': 'D1 fixed candidate-cut position',
        'anchor': anchor,
        'strategies': list(STRATEGIES),
        'seeds': list(SEEDS),
        'outer_folds': outer_folds,
        'outer_split_seed': 0,
        'inner_split_seed': '100 + outer_fold',
        'selection': 'highest mean inner positive F1; tie: fewer hard edges, then strategy order',
        'data_sha256': digest(DATA),
        'info_sha256': digest(INFO),
        'anchor_sha256': digest(ANCHOR),
    }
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

        rows = []
        inner = StratifiedKFold(3, shuffle=True, random_state=100 + outer_fold)
        for inner_fold, (train_pos, valid_pos) in enumerate(inner.split(
                train_outer, labels[train_outer])):
            for seed in SEEDS:
                for strategy in STRATEGIES:
                    config = dict(anchor, threshold=strategy)
                    result, _, _, _ = fit_score(
                        X, y, f, train_outer[train_pos], train_outer[valid_pos],
                        config, seed)
                    rows.append(dict(outer_fold=outer_fold, inner_fold=inner_fold,
                                     seed=seed, strategy=strategy, **result))
            print(f'fold {outer_fold}: inner {inner_fold + 1}/3', flush=True)
        inner_frame = pd.DataFrame(rows)
        inner_frame.to_csv(inner_path, index=False, float_format='%.10g')
        ranking = inner_frame.groupby('strategy').agg(
            f1=('positive_f1', 'mean'), edges=('hard_edges_all_nodes', 'mean'))
        ranking['order'] = [STRATEGIES.index(strategy) for strategy in ranking.index]
        selected = ranking.sort_values(
            ['f1', 'edges', 'order'], ascending=[False, True, True]).index[0]

        rows = []
        for seed in SEEDS:
            for strategy in dict.fromkeys(('random', selected)):
                config = dict(anchor, threshold=strategy)
                rules = output / f'fold_{outer_fold}_{strategy}_seed_{seed}_rules.txt'
                result, truth, predicted, probability = fit_score(
                    X, y, f, train_outer, test_outer, config, seed,
                    rules_path=rules)
                rows.append(dict(outer_fold=outer_fold, seed=seed,
                                 strategy=strategy, selected_strategy=selected,
                                 **result))
                pd.DataFrame(dict(index=test_outer, y_true=truth, y_pred=predicted,
                                  positive_probability=probability)).to_csv(
                    output / f'fold_{outer_fold}_{strategy}_seed_{seed}_predictions.csv',
                    index=False, float_format='%.10g')
        outer_frame = pd.DataFrame(rows)
        outer_frame.to_csv(outer_path, index=False, float_format='%.10g')
        inner_all.append(inner_frame)
        outer_all.append(outer_frame)
        print(f'fold {outer_fold}: selected {selected}; '
              f'inner F1 {ranking.loc[selected, "f1"]:.4f}', flush=True)

    inner_frame = pd.concat(inner_all, ignore_index=True)
    outer_frame = pd.concat(outer_all, ignore_index=True)
    inner_frame.to_csv(output / 'inner_all.csv', index=False, float_format='%.10g')
    outer_frame.to_csv(output / 'outer_all.csv', index=False, float_format='%.10g')
    print(inner_frame.groupby('strategy')[['positive_f1', 'pr_auc',
          'condition_occupied_fraction', 'hard_edges_all_nodes']].mean().round(4))
    print(outer_frame.groupby('strategy')[['positive_f1', 'macro_f1',
          'pr_auc', 'used_edges']].agg(['mean', 'std']).round(4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--outer-folds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=160)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'results/dia/structural/d1_cutpoints')
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.outer_folds, args.epochs, args.output)
