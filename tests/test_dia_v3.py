import json

import numpy as np
import pandas as pd
import torch

from experiments import dia_v3


def test_parallel_branches_only_change_one_structure_object():
    baseline = dia_v3.model_config(dia_v3.BASE)
    assert baseline['structure'] == '5@32'
    for factor, values in dia_v3.OPTIONS.items():
        for value in values:
            setting = dia_v3.one_factor(factor, value)
            assert {key for key in dia_v3.BASE if setting[key] != dia_v3.BASE[key]} <= {factor}
    deeper = dia_v3.one_factor('depth', 2)
    assert dia_v3.model_config(deeper)['structure'] == '5@32@32'


def test_joint_grid_keeps_anchor_and_screen_winners():
    selection = dict(
        winners={factor: dia_v3.one_factor(factor, values[-1])
                 for factor, values in dia_v3.OPTIONS.items()},
        active={factor: True for factor in dia_v3.OPTIONS},
    )
    grid = dia_v3.joint_settings(selection)
    assert len(grid) <= 216 + len(dia_v3.OPTIONS)
    assert dia_v3.BASE in grid
    assert all(winner in grid for winner in selection['winners'].values())
    assert any(setting['depth'] > 1 and setting['width'] > 32 for setting in grid)


def test_worker_writes_raw_predictions_and_resume_skips_fit(tmp_path, monkeypatch):
    monkeypatch.setitem(dia_v3.TRAIN, 'epochs', 1)
    output = tmp_path / 'v3'
    design_hash = dia_v3.install_design(output)
    assert dia_v3.install_design(output) == design_hash
    spec = dia_v3.job_spec(dia_v3.BASE, 'outer_0', 314, design_hash)
    directory = dia_v3.ensure_job(output, spec)
    dia_v3.worker(directory)
    assert dia_v3.completed(directory)
    result = json.loads((directory / 'result.json').read_text())
    predictions = pd.read_csv(directory / 'predictions.csv')
    assert {'index', 'y_true', 'y_pred', 'logit_negative', 'logit_positive',
            'positive_probability'} <= set(predictions.columns)
    assert len(predictions) == len(json.loads((output / 'splits.json').read_text())['outer_0']['eval'])
    assert (directory / 'rules.txt').is_file()
    assert (directory / 'model.pth').is_file()
    assert result['metrics']['hard_logit_max_delta'] == 0
    assert result['metrics']['reload_hard_logit_max_delta'] == 0
    saved = torch.load(directory / 'model.pth', map_location='cpu', weights_only=False)
    assert saved['rrl_args']['dim_list'][1:] == [5, 32, 2]
    temperature = result['metrics']['learned_temperature']
    expected = 1 / (1 + np.exp(-np.clip(
        (predictions.logit_positive - predictions.logit_negative) / temperature,
        -35, 35)))
    np.testing.assert_allclose(predictions.positive_probability, expected, atol=1e-7)

    def unexpected_run(*args, **kwargs):
        raise AssertionError('Completed fit was launched again')

    monkeypatch.setattr(dia_v3.subprocess, 'run', unexpected_run)
    dia_v3.run_jobs(output, [spec], 'resume check', workers=1, max_attempts=3)


def test_failed_job_retries_then_commits_files(tmp_path, monkeypatch):
    output = tmp_path / 'v3'
    spec = dia_v3.job_spec(dia_v3.BASE, 'inner_0_0', 314, 'frozen-design')
    directory = dia_v3.ensure_job(output, spec)
    calls = []

    def fake_worker(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            (directory / 'predictions.csv').write_text('index,y_true,y_pred\n1,0,0\n')
            (directory / 'rules.txt').write_text('rule\n')
            dia_v3.write_json(directory / 'result.json', dict(
                design_hash=spec['design_hash'],
                task_hash=dia_v3.digest(directory / 'task.json'),
                artifacts={name: dia_v3.digest(directory / name)
                           for name in ('predictions.csv', 'rules.txt')},
                prediction_rows=1))
        return type('Result', (), {'returncode': 1 if len(calls) == 1 else 0})()

    monkeypatch.setattr(dia_v3.subprocess, 'run', fake_worker)
    dia_v3.run_jobs(output, [spec], 'retry check', workers=1, max_attempts=3)
    assert len(calls) == 2
    assert dia_v3.completed(directory)
    assert len(list(directory.glob('attempt_*.log'))) == 2

    (directory / 'predictions.csv').write_text('')
    assert not dia_v3.completed(directory)


def test_deep_and_fanin_jobs_use_the_same_disk_protocol(tmp_path, monkeypatch):
    monkeypatch.setitem(dia_v3.TRAIN, 'epochs', 1)
    output = tmp_path / 'v3'
    design_hash = dia_v3.install_design(output)
    for setting in (dia_v3.one_factor('depth', 2),
                    dia_v3.one_factor('fanin', 8)):
        directory = dia_v3.ensure_job(
            output, dia_v3.job_spec(setting, 'inner_0_0', 314, design_hash))
        dia_v3.worker(directory)
        assert dia_v3.completed(directory)
        assert not (directory / 'model.pth').exists()
        assert (directory / 'result.json').is_file()


def test_subprocess_worker_reads_training_config_from_files(tmp_path, monkeypatch):
    monkeypatch.setitem(dia_v3.TRAIN, 'epochs', 1)
    output = tmp_path / 'v3'
    design_hash = dia_v3.install_design(output)
    spec = dia_v3.job_spec(dia_v3.BASE, 'inner_0_0', 2718, design_hash)
    dia_v3.run_jobs(output, [spec], 'file communication check',
                    workers=1, max_attempts=2)
    directory = dia_v3.job_dir(output, spec)
    assert dia_v3.completed(directory)
    assert json.loads((directory / 'result.json').read_text())['config']['epochs'] == 1


def test_stale_pid_does_not_block_runner(tmp_path):
    output = tmp_path / 'v3'
    output.mkdir()
    dia_v3.write_json(output / 'runner.pid', dict(pid=1))
    assert not dia_v3.runner_active(output)
    with (output / 'runner.lock').open('a+') as lock:
        dia_v3.fcntl.flock(lock, dia_v3.fcntl.LOCK_EX)
        assert dia_v3.runner_active(output)


def test_timeout_is_counted_as_a_retry(tmp_path, monkeypatch):
    output = tmp_path / 'v3'
    spec = dia_v3.job_spec(dia_v3.BASE, 'inner_0_0', 314, 'frozen-design')
    directory = dia_v3.ensure_job(output, spec)
    calls = []

    def fake_worker(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise dia_v3.subprocess.TimeoutExpired(args[0], 1)
        (directory / 'predictions.csv').write_text('index,y_true,y_pred\n1,0,0\n')
        (directory / 'rules.txt').write_text('rule\n')
        dia_v3.write_json(directory / 'result.json', dict(
            design_hash=spec['design_hash'],
            task_hash=dia_v3.digest(directory / 'task.json'),
            artifacts={name: dia_v3.digest(directory / name)
                       for name in ('predictions.csv', 'rules.txt')},
            prediction_rows=1))
        return type('Result', (), {'returncode': 0})()

    monkeypatch.setattr(dia_v3.subprocess, 'run', fake_worker)
    dia_v3.run_jobs(output, [spec], 'timeout check', workers=1, max_attempts=2)
    assert len(calls) == 2
    assert dia_v3.completed(directory)
