"""Checks for paired DIA-v4 baseline evaluation."""

import numpy as np

from experiments import dia_v4_baselines


def test_saved_protocol_matches_raw_data_and_nested_folds():
    X, y, splits, design, groups = dia_v4_baselines.load_protocol()
    assert X.shape == (597, 196)
    assert len(y) == 597 and len(groups) == 20
    assert len(design['model_seeds']) == 3
    assert len(splits['outer_r0_f0']['eval']) == 120


def test_threshold_selection_uses_fold_mean_positive_f1():
    labels = [np.array([0, 1, 1]), np.array([0, 1, 1])]
    scores = [np.array([.2, .3, .8]), np.array([.1, .4, .7])]
    threshold, mean_f1, std_f1 = dia_v4_baselines.best_threshold(labels, scores)
    assert threshold == .3
    assert mean_f1 == 1 and std_f1 == 0
