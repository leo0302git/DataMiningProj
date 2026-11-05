"""Repeated Abalone pure-rule RRL grid: cutpoint count × logical width.

Abalone-v3 supplies the fitting procedure; v4 stores its full rules losslessly
compressed. Importing this module or asking for status trains nothing.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import abalone_v3 as core


OUTPUT = ROOT / 'results/abalone/v4'
COUNTS = (10, 20, 40, 45, 50, 55, 60, 75, 100)
WIDTHS = (16, 32, 48, 64, 80, 96, 112, 128, 160, 224, 320)
SPLIT_SEEDS = (11, 23, 37, 53)
MODEL_SEEDS = (314, 2718, 161803)
BASE = dict(core.BASE, count=50, width=128, fanin=4)
TRAIN = dict(core.TRAIN)
SETTINGS = [dict(BASE, count=count, width=width)
            for count, width in itertools.product(COUNTS, WIDTHS)]
GROUPS = [(repeat, fold) for repeat in range(len(SPLIT_SEEDS)) for fold in range(5)]
PLANNED_MAX_JOBS = (len(SETTINGS) * (len(GROUPS) + 1) * 3 * len(MODEL_SEEDS)
                    + len(GROUPS) * 4 * len(MODEL_SEEDS) + 1)
assert PLANNED_MAX_JOBS <= 19000


def split_key(repeat, fold):
    return f'r{repeat}_f{fold}'


def inner_names(group):
    return ([f'full_inner_{part}' for part in range(3)] if group == 'full'
            else [f'inner_{group}_{part}' for part in range(3)])


def build_splits(length):
    indices = np.arange(length)
    splits = {}
    for repeat, split_seed in enumerate(SPLIT_SEEDS):
        outer = KFold(5, shuffle=True, random_state=split_seed)
        for fold, (train, test) in enumerate(outer.split(indices)):
            group = split_key(repeat, fold)
            splits[f'outer_{group}'] = dict(train=train.tolist(), eval=test.tolist())
            inner = KFold(3, shuffle=True, random_state=100 + 5 * repeat + fold)
            for part, (tr, va) in enumerate(inner.split(train)):
                splits[f'inner_{group}_{part}'] = dict(
                    train=train[tr].tolist(), eval=train[va].tolist())
    full_inner = KFold(3, shuffle=True, random_state=2027)
    for part, (train, valid) in enumerate(full_inner.split(indices)):
        splits[f'full_inner_{part}'] = dict(train=train.tolist(), eval=valid.tolist())
    splits['full_fit'] = dict(train=indices.tolist(), eval=indices.tolist())
    return splits


def install_design(output):
    from analysis.eda import load_abalone

    splits = build_splits(len(load_abalone()))
    sources = (*core.SOURCES, Path(__file__), ROOT / 'analysis/abalone_v4_heatmap.py')
    design = dict(
        name='Abalone-v4', data_sha256=core.digest(core.DATA),
        split_sha256=hashlib.sha256(core.canonical(splits).encode()).hexdigest(),
        source_sha256={str(path.relative_to(ROOT)): core.digest(path) for path in sources},
        base=BASE, counts=COUNTS, widths=WIDTHS, split_seeds=SPLIT_SEEDS,
        model_seeds=MODEL_SEEDS, train=TRAIN,
        planned_max_jobs=PLANNED_MAX_JOBS,
        artifact_format='lossless gzip for complete rule JSON and Markdown',
        selection='lowest mean inner RMSE; within 0.01 Rings prefer fewer logical edges',
        comparison='fixed 50@128/cap4, count-only, width-only, two-dimensional grid',
        checkpoint='one fit; interrupted fits restart with the same seed',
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


def completed(directory):
    directory = Path(directory)
    path = directory / 'result.json'
    if not path.exists():
        return False
    try:
        result = json.loads(path.read_text())
        spec = json.loads((directory / 'task.json').read_text())
        names = ['predictions.csv', 'rules.json.gz', 'rules.md.gz']
        if spec['split'].startswith('outer_') or spec['split'] == 'full_fit':
            names.append('model.pth')
        return (result['design_hash'] == spec['design_hash'] and
                result['task_hash'] == core.digest(directory / 'task.json') and
                set(result['artifacts']) == set(names) and
                all((directory / name).is_file() and
                    core.digest(directory / name) == result['artifacts'][name]
                    for name in names) and
                len((directory / 'predictions.csv').read_text().splitlines()) - 1 ==
                result['prediction_rows'])
    except (OSError, ValueError, KeyError):
        return False


def worker(directory):
    directory = Path(directory).resolve()
    if completed(directory):
        return
    core.worker(directory)
    if not core.completed(directory):
        raise RuntimeError(f'Unverified raw fit: {directory}')
    result = json.loads((directory / 'result.json').read_text())
    artifacts = dict(result['artifacts'])
    for name in ('rules.json', 'rules.md'):
        raw = directory / name
        data = raw.read_bytes()
        compressed = directory / f'{name}.gz'
        temporary = directory / f'{name}.gz.tmp'
        temporary.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
        if gzip.decompress(temporary.read_bytes()) != data:
            raise RuntimeError(f'Rule compression changed {raw}')
        os.replace(temporary, compressed)
        del artifacts[name]
        artifacts[compressed.name] = core.digest(compressed)
    result['artifacts'] = artifacts
    core.write_json(directory / 'result.json', result)
    if not completed(directory):
        raise RuntimeError(f'Unverified compressed fit: {directory}')
    for name in ('rules.json', 'rules.md'):
        (directory / name).unlink()


def result_for(output, setting, split, seed, design_hash):
    directory = core.job_dir(output, core.job_spec(setting, split, seed, design_hash))
    if not completed(directory):
        raise RuntimeError(f'Incomplete job: {directory}')
    return json.loads((directory / 'result.json').read_text())


def run_jobs(output, specs, phase, workers, max_attempts):
    directories = list(dict.fromkeys(core.ensure_job(output, spec) for spec in specs))
    pending = [directory for directory in directories if not completed(directory)]
    done = len(directories) - len(pending)
    core.status(output, phase, done, len(directories))
    print(f'{phase}: {done}/{len(directories)} complete; {len(pending)} pending', flush=True)
    attempts = {directory: 0 for directory in pending}
    iterator = iter(pending)
    failed = []

    def launch(pool, directory):
        attempts[directory] += 1
        log = directory / f'attempt_{time.time_ns()}_{attempts[directory]}.log'

        def run():
            with log.open('w') as stream:
                try:
                    return subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), 'worker', str(directory)],
                        cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                        start_new_session=True, timeout=core.JOB_TIMEOUT_SECONDS,
                        check=False).returncode
                except subprocess.TimeoutExpired:
                    stream.write(f'Worker exceeded {core.JOB_TIMEOUT_SECONDS} seconds.\n')
                    return 124

        return pool.submit(run)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}
        for _ in range(min(workers, len(pending))):
            directory = next(iterator)
            active[launch(pool, directory)] = directory
        while active:
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                directory = active.pop(future)
                try:
                    code = future.result()
                except OSError as exc:
                    code = -1
                    print(f'{phase}: could not launch {directory.name}: {exc}', flush=True)
                if code == 0 and completed(directory):
                    done += 1
                    core.status(output, phase, done, len(directories))
                    if done % 25 == 0 or done == len(directories):
                        print(f'{phase}: {done}/{len(directories)}', flush=True)
                    if not failed:
                        next_directory = next(iterator, None)
                        if next_directory is not None:
                            active[launch(pool, next_directory)] = next_directory
                elif attempts[directory] < max_attempts:
                    print(f'{phase}: retry {directory.name} ({attempts[directory]}/'
                          f'{max_attempts})', flush=True)
                    active[launch(pool, directory)] = directory
                else:
                    failed.append(directory)
                    core.write_json(directory / 'failed.json', dict(
                        phase=phase, attempts=attempts[directory], last_exit_code=code))
        if failed:
            core.status(output, f'{phase}: failed', done, len(directories))
            raise RuntimeError(f'{len(failed)} job(s) failed after {max_attempts} attempts; '
                               f'see {failed[0]}')
    core.status(output, phase, len(directories), len(directories))


def group_scores(output, group, design_hash):
    splits = inner_names(group)
    anchor = np.array([result_for(output, BASE, split, seed, design_hash)
                       ['metrics']['rmse'] for split in splits for seed in MODEL_SEEDS])
    rows = []
    for setting in SETTINGS:
        metrics = [result_for(output, setting, split, seed, design_hash)['metrics']
                   for split in splits for seed in MODEL_SEEDS]
        errors = np.array([item['rmse'] for item in metrics])
        rows.append(dict(setting=setting, rmse=float(errors.mean()),
                         paired_rmse_gain=float((anchor - errors).mean()),
                         mae=float(np.mean([item['mae'] for item in metrics])),
                         tail_mae=float(np.mean([item['tail_mae'] for item in metrics])),
                         logical_edges=float(np.mean([
                             item['logical_edges'] for item in metrics])),
                         cut_unique_fraction=float(np.mean([
                             item['cut_unique_fraction'] for item in metrics]))))
    return rows


def choose(rows):
    best = min(row['rmse'] for row in rows)
    close = [row for row in rows if row['rmse'] - best <= .01]
    return min(close, key=lambda row: (row['logical_edges'], rows.index(row)))


def select_and_summarize_inner(output, design_hash):
    winners, detail = {}, []
    for repeat, fold in GROUPS:
        group = split_key(repeat, fold)
        rows = group_scores(output, group, design_hash)
        winners[group] = dict(
            grid=choose(rows)['setting'],
            count_only=choose([row for row in rows
                               if row['setting']['width'] == BASE['width']])['setting'],
            width_only=choose([row for row in rows
                               if row['setting']['count'] == BASE['count']])['setting'])
        detail.extend(dict(repeat=repeat, fold=fold, count=row['setting']['count'],
                           width=row['setting']['width'], rmse=row['rmse'],
                           paired_rmse_gain=row['paired_rmse_gain'], mae=row['mae'],
                           tail_mae=row['tail_mae'], logical_edges=row['logical_edges'],
                           cut_unique_fraction=row['cut_unique_fraction']) for row in rows)
    core.write_json(output / 'selection.json', winners)
    frame = pd.DataFrame(detail)
    frame.to_csv(output / 'inner_grid.csv', index=False)
    by_repeat = frame.groupby(['repeat', 'count', 'width']).agg(
        paired_rmse_gain=('paired_rmse_gain', 'mean'),
        rmse=('rmse', 'mean'), mae=('mae', 'mean'),
        tail_mae=('tail_mae', 'mean'), logical_edges=('logical_edges', 'mean'),
        cut_unique_fraction=('cut_unique_fraction', 'mean')).reset_index()
    by_repeat.to_csv(output / 'inner_by_repeat.csv', index=False)
    heatmap = by_repeat.groupby(['count', 'width']).agg(
        paired_rmse_gain=('paired_rmse_gain', 'mean'),
        repeat_sd=('paired_rmse_gain', 'std'),
        positive_repeats=('paired_rmse_gain', lambda values: int((values > 0).sum())),
        rmse=('rmse', 'mean'), mae=('mae', 'mean'),
        tail_mae=('tail_mae', 'mean'), logical_edges=('logical_edges', 'mean'),
        cut_unique_fraction=('cut_unique_fraction', 'mean')).reset_index()
    assert len(heatmap) == len(SETTINGS)
    heatmap.to_csv(output / 'heatmap.csv', index=False)
    return winners


def summarize_outer(output, winners, design_hash):
    rows, predictions = [], []
    for repeat, fold in GROUPS:
        group = split_key(repeat, fold)
        variants = [('anchor', BASE), ('count_only', winners[group]['count_only']),
                    ('width_only', winners[group]['width_only']),
                    ('grid', winners[group]['grid'])]
        for stage, setting in variants:
            for seed in MODEL_SEEDS:
                spec = core.job_spec(setting, f'outer_{group}', seed, design_hash)
                directory = core.job_dir(output, spec)
                result = result_for(output, setting, f'outer_{group}', seed, design_hash)
                rows.append(dict(stage=stage, repeat=repeat, fold=fold, seed=seed,
                                 setting=core.canonical(setting),
                                 job=str(directory.relative_to(output)), **result['metrics']))
                prediction = pd.read_csv(directory / 'predictions.csv')
                prediction.insert(0, 'seed', seed)
                prediction.insert(0, 'fold', fold)
                prediction.insert(0, 'repeat', repeat)
                prediction.insert(0, 'stage', stage)
                predictions.append(prediction)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'outer_metrics.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        output / 'outer_predictions.csv', index=False, float_format='%.12g')
    anchor = frame[frame.stage == 'anchor'].set_index(['repeat', 'fold', 'seed'])
    paired = []
    for row in frame[frame.stage != 'anchor'].to_dict('records'):
        base = anchor.loc[(row['repeat'], row['fold'], row['seed'])]
        paired.append(dict(stage=row['stage'], repeat=row['repeat'], fold=row['fold'],
                           seed=row['seed'], rmse_gain=base['rmse'] - row['rmse'],
                           mae_gain=base['mae'] - row['mae'],
                           logical_edges_delta=row['logical_edges'] - base['logical_edges']))
    pd.DataFrame(paired).to_csv(output / 'paired_deltas.csv', index=False)
    summary = frame.groupby('stage').agg(
        rmse=('rmse', 'mean'), mae=('mae', 'mean'), r2=('r2', 'mean'),
        tail_mae=('tail_mae', 'mean'), logical_edges=('logical_edges', 'mean'))
    summary.to_csv(output / 'summary.csv')
    frame.groupby(['repeat', 'stage']).agg(
        rmse=('rmse', 'mean'), mae=('mae', 'mean'),
        tail_mae=('tail_mae', 'mean'), logical_edges=('logical_edges', 'mean'))\
        .to_csv(output / 'outer_by_repeat.csv')
    return summary


def summarize_jobs(output):
    rows = []
    for path in (output / 'jobs').glob('*/result.json'):
        directory = path.parent
        if not completed(directory):
            continue
        result = json.loads(path.read_text())
        rows.append(dict(job=directory.name, split=result['split'], seed=result['seed'],
                         setting=core.canonical(result['setting']),
                         predictions=str((directory / 'predictions.csv').relative_to(output)),
                         rules=str((directory / 'rules.json.gz').relative_to(output)),
                         **result['metrics']))
    pd.DataFrame(rows).to_csv(output / 'all_jobs.csv', index=False)


def pipeline(output, workers, max_attempts):
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'runner.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another Abalone-v4 runner is active in {output}') from exc
        core.write_json(output / 'runner.pid', dict(pid=os.getpid()))
        design_hash = install_design(output)
        grid_specs = [core.job_spec(setting, split, seed, design_hash)
                      for repeat, fold in GROUPS
                      for split in inner_names(split_key(repeat, fold))
                      for setting in SETTINGS for seed in MODEL_SEEDS]
        run_jobs(output, grid_specs, 'repeated inner grid', workers, max_attempts)
        winners = select_and_summarize_inner(output, design_hash)
        subprocess.run([sys.executable, str(ROOT / 'analysis/abalone_v4_heatmap.py'),
                        str(output)], cwd=ROOT, check=True)
        outer_specs = [core.job_spec(setting, f'outer_{group}', seed, design_hash)
                       for repeat, fold in GROUPS
                       for group in [split_key(repeat, fold)]
                       for setting in (BASE, winners[group]['count_only'],
                                       winners[group]['width_only'], winners[group]['grid'])
                       for seed in MODEL_SEEDS]
        run_jobs(output, outer_specs, 'outer evaluation', workers, max_attempts)
        summary = summarize_outer(output, winners, design_hash)
        full_specs = [core.job_spec(setting, f'full_inner_{part}', seed, design_hash)
                      for setting in SETTINGS for part in range(3) for seed in MODEL_SEEDS]
        run_jobs(output, full_specs, 'full-data inner grid', workers, max_attempts)
        final = choose(group_scores(output, 'full', design_hash))['setting']
        core.write_json(output / 'final_config.json', dict(
            setting=final, config=core.model_config(final, TRAIN), seed=MODEL_SEEDS[0],
            note='The full-data model has no independent test score.'))
        spec = core.job_spec(final, 'full_fit', MODEL_SEEDS[0], design_hash)
        run_jobs(output, [spec], 'full-data model', workers, max_attempts)
        directory = core.job_dir(output, spec)
        shutil.copy2(directory / 'model.pth', output / 'final_model.pth')
        for name in ('rules.json', 'rules.md'):
            temporary = output / f'.final_{name}.tmp'
            with gzip.open(directory / f'{name}.gz', 'rb') as source, temporary.open('wb') as target:
                shutil.copyfileobj(source, target)
            os.replace(temporary, output / f'final_{name}')
        summarize_jobs(output)
        core.status(output, 'complete', 1, 1)
        print(summary.round(4).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description='Abalone-v4 cutpoint count × width grid')
    parser.add_argument('action', choices=('start', 'run', 'status', 'worker'))
    parser.add_argument('job', nargs='?', type=Path)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--max-attempts', type=int, default=3)
    args = parser.parse_args()
    output = args.output.resolve()
    workers = args.workers if args.workers is not None else (
        core.available_workers() if args.action in ('start', 'run') else 1)
    if args.action == 'worker':
        if args.job is None:
            parser.error('worker requires a job directory')
        worker(args.job)
        return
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
            raise RuntimeError(f'Another Abalone-v4 runner is active in {output}')
        with (output / 'runner.log').open('a') as stream:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), 'run',
                 '--output', str(output), '--workers', str(workers),
                 '--max-attempts', str(args.max_attempts)],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
        print(f'Abalone-v4 started: pid={process.pid}, workers={workers}')
    else:
        pipeline(output, workers, args.max_attempts)


if __name__ == '__main__':
    main()
