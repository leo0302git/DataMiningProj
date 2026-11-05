"""Repeat the DIA-v4 random-forest search with a fixed 0.5 decision threshold."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import dia_v4_baselines as baseline


OUTPUT = baseline.V4 / 'rf_fixed05'
WORKERS = 2


def run_group(repeat, fold, X, y, splits, seeds):
    # Reuse the original RF search, changing only its decision-threshold candidates.
    baseline.THRESHOLDS = (.5,)
    result = baseline.evaluate_group('random_forest', repeat, fold, X, y, splits, seeds)
    assert result['selected']['threshold'] == .5
    assert all(row['threshold'] == .5 for row in result['inner_search'])
    return result


def main():
    X, y, splits, v4_design, groups = baseline.load_protocol()
    design = dict(
        name='DIA-v4 RF fixed 0.5',
        data_sha256=v4_design['data_sha256'],
        split_sha256=v4_design['split_sha256'],
        source_sha256=hashlib.sha256(Path(baseline.__file__).read_bytes()).hexdigest(),
        rf_options=baseline.RF_OPTIONS,
        rf_n_estimators=300,
        model_seeds=v4_design['model_seeds'],
        threshold=.5,
        selection='3-fold inner mean positive F1; tie: lower fold SD',
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    design_path = OUTPUT / 'design.json'
    if design_path.exists():
        if json.loads(design_path.read_text()) != json.loads(json.dumps(design)):
            raise ValueError('Fixed-threshold RF design changed; use a new output directory')
    else:
        baseline.write_json(design_path, design)

    results = {}
    pending = []
    for repeat, fold in groups:
        path = OUTPUT / 'folds' / f'random_forest_r{repeat}_f{fold}.json'
        if path.exists():
            result = json.loads(path.read_text())
            assert result['selected']['threshold'] == .5
            results[(repeat, fold)] = result
        else:
            pending.append((repeat, fold))

    if pending:
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            jobs = {pool.submit(run_group, repeat, fold, X, y, splits,
                                v4_design['model_seeds']): (repeat, fold)
                    for repeat, fold in pending}
            for job in as_completed(jobs):
                repeat, fold = jobs[job]
                result = job.result()
                baseline.write_json(
                    OUTPUT / 'folds' / f'random_forest_r{repeat}_f{fold}.json', result)
                results[(repeat, fold)] = result
                print(f'completed RF fixed 0.5 r{repeat} f{fold} '
                      f'({len(results)}/{len(groups)})', flush=True)

    baseline.OUTPUT = OUTPUT
    baseline.export_results([results[group] for group in groups])


if __name__ == '__main__':
    main()
