import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from models.rrl.optimize_dia import candidate_configs, fit_model, make_cut_points
from rrl.models import RRL
from rrl.utils import read_csv
from pathlib import Path
import abalone


def test_optimization_space_and_supervised_thresholds():
    configs = candidate_configs()
    assert len(configs) == 40
    assert {config['threshold'] for config in configs} == {
        'random', 'quantile', 'supervised'}
    assert {config['structure'] for config in configs} == {
        '3@16', '5@16', '5@32', '5@64', '10@32', '5@32@16'}

    X = np.linspace(-2, 2, 40).reshape(-1, 1)
    y = np.array([0] * 20 + [1] * 20)
    cut_points = make_cut_points(X, y, 3, 'supervised').numpy()
    assert cut_points.shape == (3, 1)
    assert np.isfinite(cut_points).all()
    assert np.any(np.abs(cut_points) < 0.5)


def test_paired_cutpoints_keep_same_initial_trainable_parameters(monkeypatch):
    monkeypatch.setattr(RRL, 'train_model', lambda self, **kwargs: None)
    dataset = Path(__file__).resolve().parents[1] / 'models/rrl/dataset'
    X, y, f, _ = read_csv(dataset / 'dia.data', dataset / 'dia.info')
    train, valid = next(StratifiedKFold(5, shuffle=True, random_state=0).split(
        X, y.iloc[:, 0]))
    config = dict(threshold='random', structure='5@16', learning_rate=.002,
                  weight_decay=.001, weighted=False, alpha=.9, beta=3, gamma=3,
                  epochs=1, temperature=.1, use_not=False)
    first, _, _, _ = fit_model(X, y, f, train, valid, config, 314,
                               paired_initialization=True)
    second, _, _, _ = fit_model(X, y, f, train, valid,
                                dict(config, threshold='quantile'), 314,
                                paired_initialization=True)
    first_params = dict(first.net.named_parameters())
    second_params = dict(second.net.named_parameters())
    assert first_params.keys() == second_params.keys()
    assert all(torch.equal(first_params[name], second_params[name])
               for name in first_params)
    assert not torch.equal(first.net.layer_list[0].cl,
                           second.net.layer_list[0].cl)


def test_dia_fanin_constraint_runs_after_optimizer_steps(monkeypatch):
    dataset = Path(__file__).resolve().parents[1] / 'models/rrl/dataset'
    X, y, f, _ = read_csv(dataset / 'dia.data', dataset / 'dia.info')
    train, valid = next(StratifiedKFold(5, shuffle=True, random_state=0).split(
        X, y.iloc[:, 0]))
    config = dict(threshold='random', structure='3@4', learning_rate=.005,
                  weight_decay=0., weighted=False, alpha=.999, beta=8, gamma=3,
                  epochs=3, temperature=1., use_not=False)
    calls = []
    original = abalone.project_fanin

    def traced(model, maximum):
        calls.append(maximum)
        original(model, maximum)

    monkeypatch.setattr(abalone, 'project_fanin', traced)
    model, _, train_loader, _ = fit_model(
        X, y, f, train, valid, config, 314,
        paired_initialization=True, max_fanin=2)
    assert len(calls) == 1 + config['epochs'] * len(train_loader)
    for layer in model.net.layer_list[1:-1]:
        for part in (layer.con_layer, layer.dis_layer):
            assert ((part.W > .5).sum(0) <= 2).all()
