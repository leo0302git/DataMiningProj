"""Evaluate the manual logistic baseline on DIA-v4 folds at threshold 0.5."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import dia_v4_baselines as baseline


OUTPUT = baseline.V4 / 'logistic_fixed05'


def main():
    X, y, splits, v4_design, groups = baseline.load_protocol()
    baseline.THRESHOLDS = (.5,)
    baseline.OUTPUT = OUTPUT
    OUTPUT.mkdir(parents=True, exist_ok=True)
    design = dict(
        name='DIA-v4 manual logistic fixed 0.5',
        data_sha256=v4_design['data_sha256'],
        split_sha256=v4_design['split_sha256'],
        source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (Path(__file__).resolve(), Path(baseline.__file__),
                                    ROOT / 'models/manual_glm/logistic.py')},
        logistic_l2=baseline.L2_VALUES,
        logistic_epochs=5000,
        threshold=.5,
        selection='3-fold inner mean positive F1; tie: lower fold SD',
    )
    design_path = OUTPUT / 'design.json'
    if design_path.exists():
        if json.loads(design_path.read_text()) != json.loads(json.dumps(design)):
            raise ValueError('Fixed-threshold logistic design changed')
    else:
        baseline.write_json(design_path, design)

    results = []
    for repeat, fold in groups:
        path = OUTPUT / 'folds' / f'manual_logistic_r{repeat}_f{fold}.json'
        if path.exists():
            result = json.loads(path.read_text())
        else:
            result = baseline.evaluate_group('manual_logistic', repeat, fold, X, y,
                                             splits, v4_design['model_seeds'])
            assert result['selected']['threshold'] == .5
            baseline.write_json(path, result)
        results.append(result)
        print(f'completed manual logistic r{repeat} f{fold}', flush=True)
    baseline.export_results(results)


if __name__ == '__main__':
    main()
