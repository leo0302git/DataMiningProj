"""Select D1-D5 on all DIA training data and save one pure-rule RRL.

Outer-fold scores live in the round directories; this full-data run only
chooses the deployment configuration and never reports a test score.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.dia_cutpoint_round import ANCHOR, DATA, INFO, SEEDS, digest, fit_score
from experiments.dia_nlaf_round import NLAF
from models.rrl.optimize_dia import fit_model, rule_complexity
from rrl.models import RRL
from rrl.utils import read_csv


STAGES = (
    ('cutpoint_position', ('random', 'quantile', 'supervised')),
    ('cutpoint_count', (5, 10, 20)),
    ('fan_in', ('none', 16, 8)),
    ('nlaf', ('paper_low', 'paper_mid', 'paper_high')),
    ('width', (16, 32, 64)),
)


def candidate_settings(chosen, stage, candidate):
    settings = dict(chosen)
    settings[stage] = candidate
    return settings


def model_config(anchor, settings):
    alpha, beta, gamma = NLAF[settings['nlaf']]
    config = dict(anchor, threshold=settings['cutpoint_position'],
                  structure=f'{settings["cutpoint_count"]}@{settings["width"]}',
                  alpha=alpha, beta=beta, gamma=gamma)
    cap = None if settings['fan_in'] == 'none' else int(settings['fan_in'])
    return config, cap


def main():
    source = ROOT / 'results/dia/structural/d5_width'
    output = ROOT / 'results/dia/structural/final'
    previous = json.loads((source / 'design.json').read_text())
    if previous['outer_folds'] != 5:
        raise ValueError('Complete D5 before fitting the final model')
    anchor = json.loads(ANCHOR.read_text())['config']
    design = dict(stages=[dict(name=name, candidates=list(candidates))
                          for name, candidates in STAGES],
                  anchor=anchor, seeds=list(SEEDS), inner_folds=3,
                  inner_split_seed=2026, final_seed=314,
                  selection='highest mean inner positive F1; tie: fewer hard edges, then candidate order',
                  d5_design_sha256=digest(source / 'design.json'),
                  data_sha256=digest(DATA), info_sha256=digest(INFO))
    output.mkdir(parents=True, exist_ok=True)
    design_path = output / 'design.json'
    if design_path.exists() and json.loads(design_path.read_text()) != design:
        raise ValueError('Existing final-model design differs')
    design_path.write_text(json.dumps(design, indent=2) + '\n')

    X, y, f, _ = read_csv(DATA, INFO)
    labels = y.iloc[:, 0].to_numpy()
    splits = list(StratifiedKFold(3, shuffle=True, random_state=2026).split(X, labels))
    chosen = dict(cutpoint_position='random', cutpoint_count=5,
                  fan_in='none', nlaf='paper_high', width=32)
    decisions = []
    for name, candidates in STAGES:
        inner_path = output / f'{name}_inner.csv'
        if inner_path.exists():
            frame = pd.read_csv(inner_path, dtype={'candidate': str})
            counts = frame.groupby('candidate').size().to_dict()
            if counts != {str(value): len(splits) * len(SEEDS) for value in candidates}:
                raise ValueError(f'Incomplete saved inner search: {inner_path}')
            print(f'{name}: reused completed inner search', flush=True)
        else:
            rows = []
            for candidate in candidates:
                settings = candidate_settings(chosen, name, candidate)
                config, cap = model_config(anchor, settings)
                for inner_fold, (train, valid) in enumerate(splits):
                    for seed in SEEDS:
                        result, _, _, _ = fit_score(X, y, f, train, valid,
                                                     config, seed, max_fanin=cap)
                        rows.append(dict(stage=name, candidate=str(candidate),
                                         inner_fold=inner_fold, seed=seed, **result))
                print(f'{name}: {candidate} done', flush=True)
            frame = pd.DataFrame(rows)
            frame.to_csv(inner_path, index=False, float_format='%.10g')
        ranking = frame.groupby('candidate').agg(
            f1=('positive_f1', 'mean'), edges=('hard_edges_all_nodes', 'mean'))
        ranking['order'] = [list(map(str, candidates)).index(value)
                            for value in ranking.index]
        winner = ranking.sort_values(
            ['f1', 'edges', 'order'], ascending=[False, True, True]).index[0]
        selected = next(value for value in candidates if str(value) == winner)
        chosen[name] = selected
        decisions.append(dict(stage=name, selected=selected,
                              mean_inner_f1=float(ranking.loc[winner, 'f1']),
                              candidates={str(value): dict(
                                  mean_inner_f1=float(ranking.loc[str(value), 'f1']),
                                  mean_hard_edges=float(ranking.loc[str(value), 'edges']))
                                  for value in candidates}))
        print(f'{name}: selected {selected}', flush=True)

    config, cap = model_config(anchor, chosen)
    indices = np.arange(len(X))
    model, encoder, train_loader, eval_loader = fit_model(
        X, y, f, indices, indices, config, seed=314,
        paired_initialization=True, max_fanin=cap)
    rule_count, used_edges = rule_complexity(
        model, encoder, train_loader, output / 'final_rules.txt')
    checkpoint = dict(model_state_dict=model.net.state_dict(),
                      rrl_args=dict(dim_list=[(encoder.discrete_flen,
                                               encoder.continuous_flen),
                                              *map(int, config['structure'].split('@')),
                                              len(encoder.y_fname)],
                                    use_not=config['use_not'], use_skip=False,
                                    use_nlaf=True, alpha=config['alpha'],
                                    beta=config['beta'], gamma=config['gamma'],
                                    temperature=config['temperature']),
                      config=config, max_fanin=cap,
                      feature_names=encoder.X_fname,
                      label_names=encoder.y_fname,
                      mean=encoder.mean.to_dict(), std=encoder.std.to_dict())
    torch.save(checkpoint, output / 'final_model.pth')

    # Verify the saved weights and hard predictions survive reloading.
    saved = torch.load(output / 'final_model.pth', map_location='cpu',
                       weights_only=False)
    cut_points = saved['model_state_dict']['layer_list.0.cl']
    restored = RRL(device_id='cpu', distributed=False, is_rank0=False,
                   cut_points=cut_points, **saved['rrl_args'])
    restored.net.load_state_dict(saved['model_state_dict'])
    original_true, original_logits = model.predict(eval_loader, binarized=True)
    restored_true, restored_logits = restored.predict(eval_loader, binarized=True)
    reload_delta = float(np.max(np.abs(original_logits - restored_logits)))
    if not np.array_equal(original_true, restored_true) or reload_delta > 1e-7:
        raise AssertionError('Reloaded hard predictions differ')
    record = dict(chosen=chosen, config=config, max_fanin=cap,
                  decisions=decisions, final_seed=314, final_train_samples=len(X),
                  rule_count=rule_count, used_edges=used_edges,
                  reload_hard_logit_max_delta=reload_delta,
                  evaluation='Use D1-D5 outer-fold records; full-data model has no held-out score')
    (output / 'final_config.json').write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
