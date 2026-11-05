"""Protocol checks for the repeated DIA-v4 grid."""

import json

import numpy as np
import pandas as pd

from experiments import dia_v4


def test_grid_and_nested_splits_cover_lower_capacity_without_leakage():
    assert len(dia_v4.SETTINGS) == 99
    assert dia_v4.BASE in dia_v4.SETTINGS
    assert dict(dia_v4.BASE, width=8, fanin=2) in dia_v4.SETTINGS
    _, y, _, _ = dia_v4.read_csv(dia_v4.core.DATA, dia_v4.core.INFO)
    labels = y.iloc[:, 0].to_numpy()
    splits = dia_v4.build_splits(labels)
    assert len(dia_v4.GROUPS) == 20
    for repeat, fold in dia_v4.GROUPS:
        group = dia_v4.split_key(repeat, fold)
        outer = splits[f'outer_{group}']
        train, test = set(outer['train']), set(outer['eval'])
        assert not train & test
        assert 29 <= int(labels[list(test)].sum()) <= 30
        inner_eval = []
        for name in dia_v4.inner_names(group):
            inner = splits[name]
            assert not set(inner['train']) & set(inner['eval'])
            assert set(inner['train']) | set(inner['eval']) == train
            inner_eval.extend(inner['eval'])
        assert set(inner_eval) == train and len(inner_eval) == len(train)


def test_small_disk_backed_grid_selects_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(dia_v4, 'SETTINGS', [dia_v4.BASE,
                                            dict(dia_v4.BASE, fanin=8),
                                            dict(dia_v4.BASE, width=8, fanin=2),
                                            dict(dia_v4.BASE, width=72)])
    monkeypatch.setattr(dia_v4, 'GROUPS', [(0, 0)])
    monkeypatch.setattr(dia_v4, 'MODEL_SEEDS', (314,))
    monkeypatch.setitem(dia_v4.TRAIN, 'epochs', 1)
    output = tmp_path / 'v4'
    design_hash = dia_v4.install_design(output)
    assert dia_v4.install_design(output) == design_hash
    group = dia_v4.split_key(0, 0)
    specs = [dia_v4.core.job_spec(setting, split, 314, design_hash)
             for setting in dia_v4.SETTINGS for split in dia_v4.inner_names(group)]
    dia_v4.core.run_jobs(output, specs, 'test inner grid', workers=2, max_attempts=2)
    winners = dia_v4.select_and_summarize_inner(output, design_hash)
    assert winners[group]['grid'] in dia_v4.SETTINGS
    assert winners[group]['cap_only'] in dia_v4.SETTINGS
    summary = pd.read_csv(output / 'heatmap.csv')
    assert len(summary) == 4
    anchor = summary[summary.fanin == 'none'].iloc[0]
    assert np.isclose(anchor.paired_f1_delta, 0)
    assert json.loads((output / 'selection.json').read_text())[group] == winners[group]
    dia_v4.core.run_jobs(output, specs, 'resume check', workers=2, max_attempts=2)
    outer_specs = [dia_v4.core.job_spec(setting, f'outer_{group}', 314, design_hash)
                   for setting in (dia_v4.BASE, winners[group]['cap_only'],
                                   winners[group]['grid'])]
    dia_v4.core.run_jobs(output, outer_specs, 'test outer', workers=2, max_attempts=2)
    outer = dia_v4.summarize_outer(output, winners, design_hash)
    assert set(outer.index) == {'anchor', 'cap_only', 'grid'}
    assert len(pd.read_csv(output / 'outer_predictions.csv')) == 3 * 120


def test_full_data_inner_names_and_plot(tmp_path):
    from analysis import dia_v4_heatmap

    assert dia_v4.inner_names('full') == [f'full_inner_{part}' for part in range(3)]
    rows = [dict(width=width, fanin='none' if cap is None else str(cap),
                 paired_f1_delta=(width - 32) / 1000, positive_repeats=3,
                 used_edges=width * (cap or 30))
            for width in dia_v4.WIDTHS for cap in dia_v4.FANINS]
    pd.DataFrame(rows).to_csv(tmp_path / 'heatmap.csv', index=False)
    dia_v4_heatmap.main(tmp_path)
    assert (tmp_path / 'width_fanin_gain_stability.png').is_file()
    assert (tmp_path / 'width_fanin_edges.png').is_file()
