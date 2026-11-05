"""Evaluate both DIA baselines on the saved DIA-v4 nested folds.

Run ``.venv/bin/python experiments/dia_v4_baselines.py`` from Proj.
Completed outer groups are saved separately, so an interrupted run resumes.
"""

import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_dia_baselines import evaluate
from models.manual_glm.logistic import LogisticRegression


V4 = ROOT / 'results/dia/v4'
OUTPUT = V4 / 'baselines'
THRESHOLDS = tuple(round(float(value), 2) for value in np.arange(.1, .901, .05))
L2_VALUES = (0., .0001, .001, .01, .1, 1.)
RF_OPTIONS = tuple(dict(max_depth=depth, min_samples_leaf=leaf,
                        max_features=features, class_weight=weight)
                   for depth, leaf, features, weight in itertools.product(
                       (4, 8, None), (1, 3, 8), ('sqrt', .5, 1.),
                       (None, 'balanced_subsample')))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')
        temporary = Path(stream.name)
    os.replace(temporary, path)


def load_protocol():
    raw = ROOT / 'data/raw/dia'
    frame = pd.concat([
        pd.read_csv(raw / 'DIA_trainingset_RDKit_descriptors.csv'),
        pd.read_csv(raw / 'DIA_testset_RDKit_descriptors.csv'),
    ], ignore_index=True)
    X = frame.drop(columns=['Label', 'SMILES']).to_numpy(dtype=float)
    y = frame['Label'].to_numpy(dtype=int)
    prepared = pd.read_csv(ROOT / 'models/rrl/dataset/dia.data', header=None).to_numpy()
    assert X.shape == (597, 196) and np.isfinite(X).all()
    assert np.allclose(X, prepared[:, :-1])
    assert np.array_equal(y, prepared[:, -1].astype(int))

    splits = json.loads((V4 / 'splits.json').read_text())
    v4_design = json.loads((V4 / 'design.json').read_text())
    split_hash = hashlib.sha256(json.dumps(
        splits, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    data_hash = hashlib.sha256((ROOT / 'models/rrl/dataset/dia.data').read_bytes()).hexdigest()
    assert split_hash == v4_design['split_sha256']
    assert data_hash == v4_design['data_sha256']
    groups = [(repeat, fold) for repeat in range(len(v4_design['split_seeds']))
              for fold in range(5)]
    for repeat, fold in groups:
        group = f'r{repeat}_f{fold}'
        outer = splits[f'outer_{group}']
        train, test = set(outer['train']), set(outer['eval'])
        assert train.isdisjoint(test) and len(train | test) == len(y)
        inner_eval = []
        for part in range(3):
            inner = splits[f'inner_{group}_{part}']
            assert set(inner['train']).isdisjoint(inner['eval'])
            assert set(inner['train']) | set(inner['eval']) == train
            inner_eval.extend(inner['eval'])
        assert len(inner_eval) == len(train) and set(inner_eval) == train
    return X, y, splits, v4_design, groups


def probabilities(model_name, params, X, y, train, valid, seed):
    if model_name == 'manual_logistic':
        scaler = StandardScaler().fit(X[train])
        model = LogisticRegression(epochs=5000, l2=params['l2']).fit(
            scaler.transform(X[train]), y[train])
        return model.predict_proba(scaler.transform(X[valid]))[:, 1]
    model = RandomForestClassifier(n_estimators=300, n_jobs=1,
                                   random_state=seed, **params).fit(X[train], y[train])
    return model.predict_proba(X[valid])[:, 1]


def best_threshold(labels, scores):
    rows = []
    for threshold in THRESHOLDS:
        fold_f1 = [f1_score(y, score >= threshold, zero_division=0)
                   for y, score in zip(labels, scores)]
        rows.append((float(np.mean(fold_f1)), -float(np.std(fold_f1)),
                     -abs(threshold - .5), threshold))
    best = max(rows)
    return best[3], best[0], -best[1]


def evaluate_group(model_name, repeat, fold, X, y, splits, model_seeds):
    group = f'r{repeat}_f{fold}'
    search = []
    candidates = ([{'l2': value} for value in L2_VALUES]
                  if model_name == 'manual_logistic' else RF_OPTIONS)
    for params in candidates:
        labels, scores = [], []
        for part in range(3):
            inner = splits[f'inner_{group}_{part}']
            train = np.asarray(inner['train'], dtype=int)
            valid = np.asarray(inner['eval'], dtype=int)
            labels.append(y[valid])
            scores.append(probabilities(model_name, params, X, y, train, valid,
                                        model_seeds[part]))
        threshold, mean_f1, std_f1 = best_threshold(labels, scores)
        search.append(dict(params=params, threshold=threshold,
                           inner_positive_f1=mean_f1, inner_f1_std=std_f1))
    choice = max(search, key=lambda row: (row['inner_positive_f1'],
                                          -row['inner_f1_std'],
                                          -abs(row['threshold'] - .5)))
    outer = splits[f'outer_{group}']
    train = np.asarray(outer['train'], dtype=int)
    test = np.asarray(outer['eval'], dtype=int)
    seeds = (model_seeds if model_name == 'random_forest' else (None,))
    fits = []
    for seed in seeds:
        score = probabilities(model_name, choice['params'], X, y, train, test, seed)
        prediction = (score >= choice['threshold']).astype(int)
        fits.append(dict(seed=seed, metrics=evaluate(y[test], prediction, score),
                         test_index=test.tolist(), y_true=y[test].tolist(),
                         positive_probability=score.tolist(), y_pred=prediction.tolist()))
    return dict(model=model_name, repeat=repeat, fold=fold, selected=choice,
                inner_search=search, outer_fits=fits)


def export_results(results):
    metrics_rows, search_rows, prediction_rows = [], [], []
    for result in results:
        base = dict(model=result['model'], repeat=result['repeat'], fold=result['fold'])
        for row in result['inner_search']:
            search_rows.append(dict(**base, params=json.dumps(row['params'], sort_keys=True),
                                    threshold=row['threshold'],
                                    inner_positive_f1=row['inner_positive_f1'],
                                    inner_f1_std=row['inner_f1_std']))
        selected = result['selected']
        for fit in result['outer_fits']:
            metrics_rows.append(dict(**base, seed=fit['seed'],
                                     params=json.dumps(selected['params'], sort_keys=True),
                                     threshold=selected['threshold'],
                                     inner_positive_f1=selected['inner_positive_f1'],
                                     **fit['metrics']))
            prediction_rows.extend(dict(**base, seed=fit['seed'], index=index,
                                        y_true=truth, y_pred=prediction,
                                        positive_probability=score)
                                   for index, truth, prediction, score in zip(
                                       fit['test_index'], fit['y_true'], fit['y_pred'],
                                       fit['positive_probability']))
    pd.DataFrame(search_rows).to_csv(OUTPUT / 'inner_search.csv', index=False)
    pd.DataFrame(metrics_rows).to_csv(OUTPUT / 'fold_metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(OUTPUT / 'outer_predictions.csv', index=False)
    metrics = ('accuracy', 'balanced_accuracy', 'macro_f1', 'positive_precision',
               'positive_recall', 'positive_f1', 'roc_auc', 'pr_auc')
    groups = pd.DataFrame(metrics_rows).groupby(['model', 'repeat', 'fold'], as_index=False)[
        list(metrics)].mean()
    groups.to_csv(OUTPUT / 'group_metrics.csv', index=False)
    summary = groups.groupby('model')[list(metrics)].agg(['mean', 'std'])
    summary.to_csv(OUTPUT / 'summary.csv')
    rrl = pd.read_csv(V4 / 'outer_metrics.csv')
    rrl_groups = rrl.groupby(['stage', 'repeat', 'fold'], as_index=False)[list(metrics)].mean()
    paired = []
    for stage in ('anchor', 'grid'):
        reference = rrl_groups[rrl_groups.stage == stage].set_index(['repeat', 'fold'])
        for row in groups.to_dict('records'):
            original = reference.loc[(row['repeat'], row['fold'])]
            paired.append(dict(model=row['model'], rrl_stage=stage,
                               repeat=row['repeat'], fold=row['fold'],
                               **{f'{metric}_minus_rrl': row[metric] - original[metric]
                                  for metric in metrics}))
    pd.DataFrame(paired).to_csv(OUTPUT / 'paired_vs_rrl.csv', index=False)
    print(summary.round(4).to_string(), flush=True)


def main():
    X, y, splits, v4_design, groups = load_protocol()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    design = dict(name='DIA-v4 paired baselines',
                  v4_data_sha256=v4_design['data_sha256'],
                  v4_split_sha256=v4_design['split_sha256'],
                  source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in (Path(__file__),
                                              ROOT / 'models/manual_glm/logistic.py')},
                  selection='3-fold inner mean positive F1; tie: lower fold SD, then threshold nearer 0.5',
                  logistic_l2=L2_VALUES, logistic_epochs=5000,
                  rf_options=RF_OPTIONS, rf_n_estimators=300,
                  thresholds=THRESHOLDS, rf_model_seeds=v4_design['model_seeds'],
                  sklearn_version=sklearn.__version__)
    design_path = OUTPUT / 'design.json'
    if design_path.exists():
        if json.loads(design_path.read_text()) != json.loads(json.dumps(design)):
            raise ValueError('Baseline design changed; use a new output directory')
    else:
        write_json(design_path, design)
    results = []
    for repeat, fold in groups:
        for model_name in ('manual_logistic', 'random_forest'):
            path = OUTPUT / 'folds' / f'{model_name}_r{repeat}_f{fold}.json'
            if path.exists():
                result = json.loads(path.read_text())
            else:
                result = evaluate_group(model_name, repeat, fold, X, y, splits,
                                        v4_design['model_seeds'])
                write_json(path, result)
            results.append(result)
            print(f'completed {model_name} r{repeat} f{fold}: '
                  f"{np.mean([fit['metrics']['positive_f1'] for fit in result['outer_fits']]):.4f}",
                  flush=True)
    export_results(results)


if __name__ == '__main__':
    main()
