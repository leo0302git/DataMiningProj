"""Repeated, paired width × fan-in experiment for DIA's pure-rule RRL."""

import argparse
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import dia_v3 as core
from rrl.utils import read_csv


OUTPUT = ROOT / 'results/dia/v4'
WIDTHS = (8, 16, 24, 32, 40, 48, 56, 64, 72)
FANINS = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, None)
SPLIT_SEEDS = (11, 23, 37, 53)
MODEL_SEEDS = (314, 2718, 161803)
BASE = dict(core.BASE)
CAP_ONLY = (None, 8, 12, 16, 24)  # The DIA-v3 connection-only protocol.
TRAIN = dict(core.TRAIN)
SETTINGS = [dict(BASE, width=width, fanin=fanin)
            for width, fanin in itertools.product(WIDTHS, FANINS)]
GROUPS = [(repeat, fold) for repeat in range(len(SPLIT_SEEDS)) for fold in range(5)]


def split_key(repeat, fold):
    return f'r{repeat}_f{fold}'


def inner_names(group):
    return ([f'full_inner_{part}' for part in range(3)] if group == 'full'
            else [f'inner_{group}_{part}' for part in range(3)])


def build_splits(labels):
    indices = np.arange(len(labels))
    splits = {}
    for repeat, split_seed in enumerate(SPLIT_SEEDS):
        outer = StratifiedKFold(5, shuffle=True, random_state=split_seed)
        for fold, (train, test) in enumerate(outer.split(indices, labels)):
            group = split_key(repeat, fold)
            splits[f'outer_{group}'] = dict(train=train.tolist(), eval=test.tolist())
            inner = StratifiedKFold(3, shuffle=True, random_state=100 + 5 * repeat + fold)
            for part, (tr, va) in enumerate(inner.split(train, labels[train])):
                splits[f'inner_{group}_{part}'] = dict(
                    train=train[tr].tolist(), eval=train[va].tolist())
    full_inner = StratifiedKFold(3, shuffle=True, random_state=2027)
    for part, (train, valid) in enumerate(full_inner.split(indices, labels)):
        splits[f'full_inner_{part}'] = dict(train=train.tolist(), eval=valid.tolist())
    splits['full_fit'] = dict(train=indices.tolist(), eval=indices.tolist())
    return splits


def install_design(output):
    _, y, _, _ = read_csv(core.DATA, core.INFO)
    labels = y.iloc[:, 0].to_numpy()
    splits = build_splits(labels)
    source_paths = (*core.SOURCES, Path(__file__))
    design = dict(
        name='DIA-v4', data_sha256=core.digest(core.DATA),
        info_sha256=core.digest(core.INFO),
        split_sha256=hashlib.sha256(core.canonical(splits).encode()).hexdigest(),
        source_sha256={str(path.relative_to(ROOT)): core.digest(path)
                       for path in source_paths},
        base=BASE, widths=WIDTHS, fanins=FANINS, split_seeds=SPLIT_SEEDS,
        model_seeds=MODEL_SEEDS, train=TRAIN,
        selection='mean inner positive F1; within 0.005, prefer fewer used edges',
        comparison='fixed anchor, DIA-v3 cap-only choices, full two-dimensional grid',
        job_timeout_seconds=core.JOB_TIMEOUT_SECONDS,
    )
    design = json.loads(core.canonical(design))
    path = output / 'design.json'
    if path.exists() and json.loads(path.read_text()) != design:
        raise ValueError(f'Design, data or source changed; use a new output directory: {output}')
    if not path.exists():
        core.write_json(path, design)
    path = output / 'splits.json'
    if path.exists() and json.loads(path.read_text()) != splits:
        raise ValueError(f'Saved splits changed: {path}')
    if not path.exists():
        core.write_json(path, splits)
    return core.digest(output / 'design.json')


def metrics_for(output, setting, split, seed, design_hash):
    return core.result_for(output, setting, split, seed, design_hash)['metrics']


def group_scores(output, group, design_hash):
    splits = inner_names(group)
    anchor = np.array([metrics_for(output, BASE, split, seed, design_hash)['positive_f1']
                       for split in splits for seed in MODEL_SEEDS])
    rows = []
    for setting in SETTINGS:
        metrics = [metrics_for(output, setting, split, seed, design_hash)
                   for split in splits for seed in MODEL_SEEDS]
        f1 = np.array([item['positive_f1'] for item in metrics])
        rows.append(dict(setting=setting, positive_f1=float(f1.mean()),
                         paired_f1_delta=float((f1 - anchor).mean()),
                         macro_f1=float(np.mean([item['macro_f1'] for item in metrics])),
                         balanced_accuracy=float(np.mean([
                             item['balanced_accuracy'] for item in metrics])),
                         used_edges=float(np.mean([item['used_edges'] for item in metrics]))))
    return rows


def choose(rows):
    best = max(row['positive_f1'] for row in rows)
    close = [row for row in rows if best - row['positive_f1'] <= .005]
    return min(close, key=lambda row: (row['used_edges'], rows.index(row)))


def select_and_summarize_inner(output, design_hash):
    winners = {}
    detail = []
    for repeat, fold in GROUPS:
        group = split_key(repeat, fold)
        rows = group_scores(output, group, design_hash)
        winners[group] = dict(
            grid=choose(rows)['setting'],
            cap_only=choose([row for row in rows if row['setting']['width'] == 32
                             and row['setting']['fanin'] in CAP_ONLY])['setting'])
        detail.extend(dict(repeat=repeat, fold=fold, width=row['setting']['width'],
                           fanin='none' if row['setting']['fanin'] is None
                           else str(row['setting']['fanin']),
                           positive_f1=row['positive_f1'],
                           paired_f1_delta=row['paired_f1_delta'],
                           macro_f1=row['macro_f1'],
                           balanced_accuracy=row['balanced_accuracy'],
                           used_edges=row['used_edges']) for row in rows)
    core.write_json(output / 'selection.json', winners)
    frame = pd.DataFrame(detail)
    frame.to_csv(output / 'inner_grid.csv', index=False)
    by_repeat = frame.groupby(['repeat', 'width', 'fanin']).agg(
        paired_f1_delta=('paired_f1_delta', 'mean'),
        positive_f1=('positive_f1', 'mean'),
        used_edges=('used_edges', 'mean')).reset_index()
    by_repeat.to_csv(output / 'inner_by_repeat.csv', index=False)
    heatmap = by_repeat.groupby(['width', 'fanin']).agg(
        paired_f1_delta=('paired_f1_delta', 'mean'),
        repeat_sd=('paired_f1_delta', 'std'),
        positive_repeats=('paired_f1_delta', lambda values: int((values > 0).sum())),
        positive_f1=('positive_f1', 'mean'),
        used_edges=('used_edges', 'mean')).reset_index()
    assert len(heatmap) == len(SETTINGS)
    heatmap.to_csv(output / 'heatmap.csv', index=False)
    return winners


def summarize_outer(output, winners, design_hash):
    rows, predictions = [], []
    for repeat, fold in GROUPS:
        group = split_key(repeat, fold)
        for stage, setting in [('anchor', BASE),
                               ('cap_only', winners[group]['cap_only']),
                               ('grid', winners[group]['grid'])]:
            for seed in MODEL_SEEDS:
                spec = core.job_spec(setting, f'outer_{group}', seed, design_hash)
                result = core.result_for(output, setting, f'outer_{group}', seed, design_hash)
                directory = core.job_dir(output, spec)
                rows.append(dict(stage=stage, repeat=repeat, fold=fold, seed=seed,
                                 setting=core.canonical(setting),
                                 job=str(directory.relative_to(output)), **result['metrics']))
                pred = pd.read_csv(directory / 'predictions.csv')
                pred.insert(0, 'seed', seed)
                pred.insert(0, 'fold', fold)
                pred.insert(0, 'repeat', repeat)
                pred.insert(0, 'stage', stage)
                predictions.append(pred)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'outer_metrics.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        output / 'outer_predictions.csv', index=False)
    anchor = frame[frame.stage == 'anchor'].set_index(['repeat', 'fold', 'seed'])
    paired = []
    for row in frame[frame.stage != 'anchor'].to_dict('records'):
        base = anchor.loc[(row['repeat'], row['fold'], row['seed'])]
        paired.append(dict(stage=row['stage'], repeat=row['repeat'],
                           fold=row['fold'], seed=row['seed'],
                           positive_f1_delta=row['positive_f1'] - base['positive_f1'],
                           macro_f1_delta=row['macro_f1'] - base['macro_f1'],
                           used_edges_delta=row['used_edges'] - base['used_edges']))
    pd.DataFrame(paired).to_csv(output / 'paired_deltas.csv', index=False)
    summary = frame.groupby('stage').agg(
        positive_f1=('positive_f1', 'mean'), macro_f1=('macro_f1', 'mean'),
        balanced_accuracy=('balanced_accuracy', 'mean'),
        precision=('positive_precision', 'mean'),
        recall=('positive_recall', 'mean'),
        used_edges=('used_edges', 'mean'))
    summary.to_csv(output / 'summary.csv')
    return summary


def pipeline(output, workers, max_attempts):
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'runner.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another DIA-v4 runner is active in {output}') from exc
        core.write_json(output / 'runner.pid', dict(pid=os.getpid()))
        design_hash = install_design(output)
        grid_specs = [core.job_spec(setting, split, seed, design_hash)
                      for repeat, fold in GROUPS
                      for split in inner_names(split_key(repeat, fold))
                      for setting in SETTINGS for seed in MODEL_SEEDS]
        core.run_jobs(output, grid_specs, 'repeated inner grid', workers, max_attempts)
        winners = select_and_summarize_inner(output, design_hash)
        subprocess.run([sys.executable, str(ROOT / 'analysis/dia_v4_heatmap.py'),
                        str(output)], cwd=ROOT, check=True)
        outer_specs = [core.job_spec(setting, f'outer_{group}', seed, design_hash)
                       for repeat, fold in GROUPS
                       for group in [split_key(repeat, fold)]
                       for setting in (BASE, winners[group]['cap_only'], winners[group]['grid'])
                       for seed in MODEL_SEEDS]
        core.run_jobs(output, outer_specs, 'outer evaluation', workers, max_attempts)
        summary = summarize_outer(output, winners, design_hash)
        full_specs = [core.job_spec(setting, f'full_inner_{part}', seed, design_hash)
                      for setting in SETTINGS for part in range(3) for seed in MODEL_SEEDS]
        core.run_jobs(output, full_specs, 'full-data inner grid', workers, max_attempts)
        full_rows = group_scores(output, 'full', design_hash)
        final = choose(full_rows)['setting']
        core.write_json(output / 'final_config.json', dict(
            setting=final, config=core.model_config(final, TRAIN), seed=MODEL_SEEDS[0],
            note='The full-data model has no independent test score.'))
        spec = core.job_spec(final, 'full_fit', MODEL_SEEDS[0], design_hash)
        core.run_jobs(output, [spec], 'full-data model', workers, max_attempts)
        directory = core.job_dir(output, spec)
        shutil.copy2(directory / 'model.pth', output / 'final_model.pth')
        shutil.copy2(directory / 'rules.txt', output / 'final_rules.txt')
        core.summarize_jobs(output)
        core.status(output, 'complete', 1, 1)
        print(summary.round(4).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description='DIA-v4 repeated width × fan-in grid')
    parser.add_argument('action', choices=('start', 'run', 'status'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--max-attempts', type=int, default=3)
    args = parser.parse_args()
    output = args.output.resolve()
    workers = args.workers if args.workers is not None else core.available_workers()
    if args.action == 'status':
        pid_path = output / 'runner.pid'
        pid = json.loads(pid_path.read_text())['pid'] if pid_path.exists() else None
        print(f'runner: {"active" if core.runner_active(output) else "stopped"}'
              + (f' (last pid {pid})' if pid is not None else ''))
        path = output / 'status.json'
        print(f'status.json: {path.read_text().strip() if path.exists() else "not created"}')
        print(f'log: {output / "runner.log"}')
        return
    if workers < 1 or args.max_attempts < 1:
        parser.error('workers and max-attempts must be positive')
    if args.action == 'start':
        output.mkdir(parents=True, exist_ok=True)
        if core.runner_active(output):
            raise RuntimeError(f'Another DIA-v4 runner is active in {output}')
        with (output / 'runner.log').open('a') as stream:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), 'run',
                 '--output', str(output), '--workers', str(workers),
                 '--max-attempts', str(args.max_attempts)],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
        print(f'DIA-v4 started: pid={process.pid}, workers={workers}')
    else:
        pipeline(output, workers, args.max_attempts)


if __name__ == '__main__':
    main()
