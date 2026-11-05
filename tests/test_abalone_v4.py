"""Protocol checks for Abalone-v4; these tests never train a model."""

import gzip
import json

from experiments import abalone_v4


def test_grid_changes_only_cutpoint_count_and_width():
    assert len(abalone_v4.SETTINGS) == 99
    assert abalone_v4.BASE in abalone_v4.SETTINGS
    assert len({abalone_v4.core.canonical(setting)
                for setting in abalone_v4.SETTINGS}) == 99
    assert all(setting['position'] == 'quantile' and setting['fanin'] == 4
               and setting['depth'] == 1 for setting in abalone_v4.SETTINGS)
    config = abalone_v4.core.model_config(abalone_v4.BASE, abalone_v4.TRAIN)
    assert config['structure'] == '50@128' and config['max_fanin'] == 4
    assert len(abalone_v4.GROUPS) * 3 * len(abalone_v4.SETTINGS) * \
        len(abalone_v4.MODEL_SEEDS) == 17820
    assert abalone_v4.PLANNED_MAX_JOBS == 18952


def test_repeated_nested_splits_keep_outer_test_unseen():
    splits = abalone_v4.build_splits(101)
    assert len(splits) == 84
    for repeat in range(4):
        outer_tests = []
        for fold in range(5):
            group = abalone_v4.split_key(repeat, fold)
            outer = splits[f'outer_{group}']
            train, test = set(outer['train']), set(outer['eval'])
            assert not train & test
            outer_tests.extend(test)
            for inner_name in abalone_v4.inner_names(group):
                inner = splits[inner_name]
                fit, valid = set(inner['train']), set(inner['eval'])
                assert fit | valid == train
                assert not fit & valid
        assert sorted(outer_tests) == list(range(101))


def test_selection_prefers_fewer_edges_within_rmse_tolerance():
    rows = [dict(rmse=2.100, logical_edges=100),
            dict(rmse=2.108, logical_edges=50),
            dict(rmse=2.112, logical_edges=1)]
    assert abalone_v4.choose(rows) is rows[1]


def test_rules_are_verified_compressed_and_recoverable(tmp_path, monkeypatch):
    output = tmp_path / 'v4'
    spec = abalone_v4.core.job_spec(abalone_v4.BASE, 'inner_r0_f0_0', 314, 'design')
    directory = abalone_v4.core.ensure_job(output, spec)
    originals = dict(predictions=b'index,y_true,y_pred\n0,9,9\n',
                     json=b'{"connections":[' + b'0,' * 1000 + b'1]}',
                     markdown=b'# Rules\n' + b'Rule 0\n' * 20)
    calls = []

    def fake_fit(path):
        calls.append(path)
        for name, data in [('predictions.csv', originals['predictions']),
                           ('rules.json', originals['json']),
                           ('rules.md', originals['markdown'])]:
            (path / name).write_bytes(data)
        abalone_v4.core.write_json(path / 'result.json', dict(
            design_hash='design', task_hash=abalone_v4.core.digest(path / 'task.json'),
            split=spec['split'], seed=314, setting=abalone_v4.BASE,
            prediction_rows=1, metrics=dict(rmse=0.),
            artifacts={name: abalone_v4.core.digest(path / name)
                       for name in ('predictions.csv', 'rules.json', 'rules.md')}))

    monkeypatch.setattr(abalone_v4.core, 'worker', fake_fit)
    abalone_v4.worker(directory)
    assert abalone_v4.completed(directory)
    assert gzip.decompress((directory / 'rules.json.gz').read_bytes()) == originals['json']
    assert gzip.decompress((directory / 'rules.md.gz').read_bytes()) == originals['markdown']
    assert not (directory / 'rules.json').exists()
    assert not (directory / 'rules.md').exists()
    assert set(json.loads((directory / 'result.json').read_text())['artifacts']) == {
        'predictions.csv', 'rules.json.gz', 'rules.md.gz'}
    abalone_v4.summarize_jobs(output)
    assert 'rules.json.gz' in (output / 'all_jobs.csv').read_text()
    abalone_v4.worker(directory)
    assert len(calls) == 1
    (directory / 'rules.json.gz').write_bytes(b'corrupt')
    assert not abalone_v4.completed(directory)
    abalone_v4.worker(directory)
    assert len(calls) == 2 and abalone_v4.completed(directory)

    def unexpected_launch(*args, **kwargs):
        raise AssertionError('A completed fit was launched again')

    monkeypatch.setattr(abalone_v4.subprocess, 'run', unexpected_launch)
    abalone_v4.run_jobs(output, [spec], 'resume check', workers=1, max_attempts=2)
