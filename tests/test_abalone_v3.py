"""Small protocol checks for the disk-backed Abalone-v3 runner."""

import json

import numpy as np
import pandas as pd
import torch

from experiments import abalone_v3


def test_branches_change_one_structure_object():
    assert abalone_v3.model_config(abalone_v3.BASE)['structure'] == '20@64'
    for factor, values in abalone_v3.OPTIONS.items():
        for value in values:
            setting = abalone_v3.one_factor(factor, value)
            assert {name for name in abalone_v3.BASE
                    if setting[name] != abalone_v3.BASE[name]} <= {factor}
    assert abalone_v3.model_config(abalone_v3.one_factor('depth', 3))['structure'] == \
        '20@64@64@64'


def test_joint_grid_keeps_reference_and_tree_cap_control():
    selection = dict(winners={factor: abalone_v3.one_factor(factor, values[-1])
                              for factor, values in abalone_v3.OPTIONS.items()},
                     active={factor: True for factor in abalone_v3.OPTIONS})
    grid = abalone_v3.joint_settings(selection)
    assert len(grid) <= 72 + len(abalone_v3.OPTIONS) + 4
    assert abalone_v3.BASE in grid
    assert dict(abalone_v3.BASE, position='tree', fanin=8) in grid
    assert all(winner in grid for winner in selection['winners'].values())


def test_worker_exports_pure_rules_and_restart_skips_completed_job(tmp_path, monkeypatch):
    monkeypatch.setitem(abalone_v3.TRAIN, 'epochs', 1)
    output = tmp_path / 'abalone_v3'
    design_hash = abalone_v3.install_design(output)
    spec = abalone_v3.job_spec(abalone_v3.BASE, 'outer_0', 314, design_hash)
    directory = abalone_v3.ensure_job(output, spec)
    abalone_v3.worker(directory)
    assert abalone_v3.completed(directory)
    result = json.loads((directory / 'result.json').read_text())
    predictions = pd.read_csv(directory / 'predictions.csv')
    assert len(predictions) == len(json.loads((output / 'splits.json').read_text())['outer_0']['eval'])
    assert {'index', 'Sex', 'y_true', 'y_pred', 'residual'} <= set(predictions)
    assert (directory / 'rules.json').is_file()
    assert (directory / 'rules.md').is_file()
    assert (directory / 'model.pth').is_file()
    assert result['metrics']['export_max_delta'] < 1e-6
    assert result['metrics']['reload_max_delta'] < 1e-6
    saved = torch.load(directory / 'model.pth', map_location='cpu', weights_only=False)
    assert saved['head']['linear_weights'] == []
    assert saved['head']['hinge_knots'] is None
    assert np.isfinite(predictions.y_pred).all()

    def unexpected_run(*args, **kwargs):
        raise AssertionError('Completed fit was launched again')

    monkeypatch.setattr(abalone_v3.subprocess, 'run', unexpected_run)
    abalone_v3.run_jobs(output, [spec], 'resume check', workers=1, max_attempts=3)
    (directory / 'predictions.csv').write_text('')
    assert not abalone_v3.completed(directory)


def test_deep_tree_cap_job_keeps_full_rule_graph(tmp_path, monkeypatch):
    monkeypatch.setitem(abalone_v3.TRAIN, 'epochs', 1)
    output = tmp_path / 'abalone_v3'
    design_hash = abalone_v3.install_design(output)
    setting = dict(abalone_v3.BASE, position='tree', fanin=8, depth=2)
    spec = abalone_v3.job_spec(setting, 'inner_0_0', 2718, design_hash)
    directory = abalone_v3.ensure_job(output, spec)
    abalone_v3.worker(directory)
    assert abalone_v3.completed(directory)
    graph = json.loads((directory / 'rules.json').read_text())
    assert len(graph['layers']) == 2
    assert not (directory / 'model.pth').exists()
    assert json.loads((directory / 'result.json').read_text())['metrics']['max_literals'] <= 8


def test_subprocess_worker_reads_frozen_training_config(tmp_path, monkeypatch):
    monkeypatch.setitem(abalone_v3.TRAIN, 'epochs', 1)
    output = tmp_path / 'abalone_v3'
    design_hash = abalone_v3.install_design(output)
    spec = abalone_v3.job_spec(abalone_v3.BASE, 'inner_0_0', 314, design_hash)
    abalone_v3.run_jobs(output, [spec], 'file communication check', workers=1,
                        max_attempts=2)
    directory = abalone_v3.job_dir(output, spec)
    assert abalone_v3.completed(directory)
    assert json.loads((directory / 'result.json').read_text())['config']['epochs'] == 1
