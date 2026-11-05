"""Ridge and tuned forest on exactly the Abalone-v4 outer/inner splits."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.eda import load_abalone
from experiments.run_abalone import scores
from models.manual_glm.ridge import RidgeRegression
from models.rrl.abalone import prepare

V4 = ROOT / 'results/abalone/v4'
OUT = V4 / 'baselines_grid'
SEEDS = (314, 2718, 161803)
RIDGE_ALPHAS = (0., .001, .01, .1, 1.)
FORESTS = tuple(dict(n_estimators=300, max_depth=depth,
                     min_samples_leaf=leaf, max_features=features)
                for depth in (8, 20, None) for leaf in (1, 3, 8)
                for features in (.4, 1.))


def predict(kind, config, train, test, seed):
    X, state = prepare(train)
    Xt, _ = prepare(test, state)
    if kind == 'ridge':
        model = RidgeRegression(config)
    else:
        model = RandomForestRegressor(**config, random_state=seed, n_jobs=1)
    model.fit(X, train.Rings.to_numpy(float))
    return model.predict(Xt)


def run_fold(group, splits, out):
    frame = load_abalone()
    outer = splits[f'outer_{group}']
    outer_train = set(outer['train'])
    train, test = frame.iloc[outer['train']], frame.iloc[outer['eval']]
    records = []
    for kind, pool in [('ridge', RIDGE_ALPHAS), ('forest', FORESTS)]:
        path = out / f'{group}_{kind}.json'
        if path.exists():
            records.append(json.loads(path.read_text()))
            continue
        ranking = []
        for index, config in enumerate(pool):
            errors = []
            for part in range(3):
                split = splits[f'inner_{group}_{part}']
                assert set(split['train']).issubset(outer_train)
                assert set(split['eval']).issubset(outer_train)
                assert not set(split['train']).intersection(split['eval'])
                inner_train = frame.iloc[split['train']]
                inner_valid = frame.iloc[split['eval']]
                prediction = predict(kind, config, inner_train, inner_valid, SEEDS[0])
                errors.append(scores(inner_valid.Rings.to_numpy(float), prediction)['rmse'])
            ranking.append(dict(candidate=index, mean_rmse=float(np.mean(errors)),
                                inner_rmse=errors))
        chosen = min(ranking, key=lambda row: (row['mean_rmse'], row['candidate']))['candidate']
        predictions = []
        for seed in (SEEDS if kind == 'forest' else (SEEDS[0],)):
            value = predict(kind, pool[chosen], train, test, seed)
            predictions.append(dict(seed=seed, prediction=value,
                                    metrics=scores(test.Rings.to_numpy(float), value)))
        row = dict(group=group, kind=kind, chosen=chosen, config=pool[chosen],
                   search=ranking, repeat=int(group[1]), fold=int(group[4]),
                   metrics={metric: float(np.mean([entry['metrics'][metric] for entry in predictions]))
                            for metric in ('rmse', 'mae', 'r2', 'tail_mae')},
                   tail_n=int(predictions[0]['metrics']['tail_n']))
        table = pd.DataFrame(dict(index=frame.iloc[outer['eval']].index,
                                  Rings=test.Rings.to_numpy(float),
                                  **{f'prediction_{item["seed"]}': item['prediction'] for item in predictions}))
        table.to_csv(out / f'{group}_{kind}_predictions.csv', index=False)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(row, indent=2) + '\n')
        os.replace(temporary, path)
        records.append(row)
        print(group, kind, chosen, round(row['metrics']['rmse'], 4), flush=True)
    return records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = (V4 / 'splits.json').read_bytes()
    splits = json.loads(raw)
    design = dict(split_sha256=hashlib.sha256(raw).hexdigest(),
                  seeds=SEEDS, ridge_alphas=RIDGE_ALPHAS, forests=FORESTS,
                  selection='three inner folds, minimum mean RMSE; forest inner seed 314',
                  outer='one Ridge model and three independent forest seeds per test fold')
    design = json.loads(json.dumps(design))
    manifest = OUT / 'design.json'
    if manifest.exists() and json.loads(manifest.read_text()) != design:
        raise ValueError('Baseline design changed; use a different result directory')
    manifest.write_text(json.dumps(design, indent=2) + '\n')
    groups = [f'r{repeat}_f{fold}' for repeat in range(4) for fold in range(5)]
    rows = []
    with ProcessPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(run_fold, group, splits, OUT) for group in groups]
        for future in as_completed(futures):
            rows.extend(future.result())
    simple = [dict(group=row['group'], repeat=row['repeat'], fold=row['fold'],
                   kind=row['kind'], chosen=row['chosen'], **row['metrics']) for row in rows]
    assert len(simple) == 40 and len({(row['group'], row['kind']) for row in simple}) == 40
    pd.DataFrame(simple).sort_values(['kind', 'repeat', 'fold']).to_csv(OUT / 'outer_metrics.csv', index=False)
    print(pd.DataFrame(simple).groupby('kind')[['rmse', 'mae', 'r2', 'tail_mae']].mean())


if __name__ == '__main__':
    main()
