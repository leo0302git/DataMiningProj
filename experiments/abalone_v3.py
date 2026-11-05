"""Abalone-v3: independent pure-rule RRL structure screens, then a small joint grid.

Run ``.venv/bin/python experiments/abalone_v3.py start`` from Proj/.
Each fit is a disk-backed job and completed jobs survive interruption.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'models/rrl'))

DATA = ROOT / 'data/raw/abalone/abalone.data'
DEFAULT_OUTPUT = ROOT / 'results/abalone/v3'
SEEDS = (314, 2718)
BASE = dict(position='quantile', count=20, width=64, fanin=None, depth=1)
OPTIONS = {
    'position': ('quantile', 'local_supervised', 'tree'),
    'count': (10, 20, 40, 50),
    'width': (32, 64, 128, 256),
    'fanin': (None, 4, 8, 12, 16),
    'depth': (1, 2, 3),
}
TRAIN = dict(lr=.002, wd=0., alpha=.999, beta=8, gamma=3, epochs=320,
             loss='huber', transform='log', use_not=False, paired_init=True,
             init_literals=0, full_categories=False, rule_head_alpha=.1,
             stop_patience=3, monitor_every=10, min_delta=.001)
JOB_TIMEOUT_SECONDS = 3600
SOURCES = (
    Path(__file__), ROOT / 'experiments/abalone_pure_rrl.py',
    ROOT / 'experiments/explore_abalone.py', ROOT / 'experiments/run_abalone.py',
    ROOT / 'analysis/eda.py', ROOT / 'analysis/abalone_eda.py',
    ROOT / 'models/rrl/abalone.py', ROOT / 'models/rrl/abalone_refine.py',
    ROOT / 'models/rrl/rrl/models.py', ROOT / 'models/rrl/rrl/components.py',
    ROOT / 'models/rrl/rrl/utils.py', ROOT / 'models/manual_glm/ridge.py',
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        temporary = Path(stream.name)
    os.replace(temporary, path)


def model_config(setting, train=None):
    return dict(TRAIN if train is None else train, threshold=setting['position'],
                structure='@'.join([str(setting['count'])] +
                                   [str(setting['width'])] * setting['depth']),
                max_fanin=setting['fanin'])


def one_factor(factor, value):
    return dict(BASE, **{factor: value})


def build_splits(length):
    indices = np.arange(length)
    splits = {}
    for fold, (train, test) in enumerate(KFold(5, shuffle=True, random_state=0).split(indices)):
        splits[f'outer_{fold}'] = dict(train=train.tolist(), eval=test.tolist())
        for part, (tr, va) in enumerate(KFold(3, shuffle=True, random_state=100+fold).split(train)):
            splits[f'inner_{fold}_{part}'] = dict(train=train[tr].tolist(), eval=train[va].tolist())
    for part, (train, valid) in enumerate(KFold(3, shuffle=True, random_state=2026).split(indices)):
        splits[f'full_inner_{part}'] = dict(train=train.tolist(), eval=valid.tolist())
    splits['full_fit'] = dict(train=indices.tolist(), eval=indices.tolist())
    return splits


def inner_names(group):
    return ([f'inner_{group}_{part}' for part in range(3)] if group != 'full'
            else [f'full_inner_{part}' for part in range(3)])


def job_spec(setting, split, seed, design_hash):
    return dict(setting=setting, split=split, seed=seed, design_hash=design_hash)


def job_dir(output, spec):
    return output / 'jobs' / hashlib.sha256(canonical(spec).encode()).hexdigest()[:20]


def ensure_job(output, spec):
    directory = job_dir(output, spec)
    path = directory / 'task.json'
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError(f'Job ID collision: {path}')
    else:
        write_json(path, spec)
    return directory


def completed(directory):
    path = directory / 'result.json'
    if not path.exists():
        return False
    try:
        result = json.loads(path.read_text())
        spec = json.loads((directory / 'task.json').read_text())
        names = ['predictions.csv', 'rules.json', 'rules.md']
        if spec['split'].startswith('outer_') or spec['split'] == 'full_fit':
            names.append('model.pth')
        return (result['design_hash'] == spec['design_hash'] and
                result['task_hash'] == digest(directory / 'task.json') and
                set(result['artifacts']) == set(names) and
                all((directory / name).is_file() and
                    digest(directory / name) == result['artifacts'][name] for name in names) and
                len((directory / 'predictions.csv').read_text().splitlines()) - 1 ==
                result['prediction_rows'])
    except (OSError, ValueError, KeyError):
        return False


def result_for(output, setting, split, seed, design_hash):
    directory = job_dir(output, job_spec(setting, split, seed, design_hash))
    if not completed(directory):
        raise RuntimeError(f'Incomplete job: {directory}')
    return json.loads((directory / 'result.json').read_text())


def install_design(output):
    from analysis.eda import load_abalone

    splits = build_splits(len(load_abalone()))
    design = dict(
        name='Abalone-v3', data_sha256=digest(DATA),
        split_sha256=hashlib.sha256(canonical(splits).encode()).hexdigest(),
        source_sha256={str(path.relative_to(ROOT)): digest(path) for path in SOURCES},
        base=BASE, options=OPTIONS, train=TRAIN, seeds=SEEDS,
        outer='KFold(5, shuffle=True, random_state=0)',
        inner='KFold(3, shuffle=True, random_state=100+outer_fold)',
        full_inner='KFold(3, shuffle=True, random_state=2026)',
        selection='lowest mean inner RMSE; within 0.01 Rings prefer fewer logical edges',
        grid_gate='paired inner RMSE gain >= 0.01 in at least 4/6 fits; '
                  'fanin also enters for >=25% fewer edges with RMSE loss <=0.01',
        fixed_interaction='quantile/tree x no-cap/cap8, fitted only on training data',
        checkpoint='one fit; interrupted fits restart with the same seed',
        job_timeout_seconds=JOB_TIMEOUT_SECONDS,
    )
    design = json.loads(canonical(design))
    design_path = output / 'design.json'
    if design_path.exists() and json.loads(design_path.read_text()) != design:
        raise ValueError(f'Run design or source changed; use a new output directory: {output}')
    if not design_path.exists():
        write_json(design_path, design)
    split_path = output / 'splits.json'
    if split_path.exists() and json.loads(split_path.read_text()) != splits:
        raise ValueError(f'Saved splits differ: {split_path}')
    if not split_path.exists():
        write_json(split_path, splits)
    return digest(design_path)


def diagnostics(graph, train):
    from models.rrl.abalone import prepare, predict_rules

    lengths = np.concatenate([np.r_[np.asarray(layer['conjunction']).sum(axis=0),
                                    np.asarray(layer['disjunction']).sum(axis=0)]
                              for layer in graph['layers']])
    rules = predict_rules(graph, train, return_rules=True)
    support = rules.mean(axis=0)
    nonconstant = (support > 0) & (support < 1)
    X, state = prepare(train, graph['preprocessing'])
    ndisc = len(state['categories']) if state.get('full_categories') else len(state['categories'])-1
    cuts = np.asarray(graph['thresholds'])
    fractions = (X[:, None, ndisc:] > cuts[None, :, :]).mean(axis=0)
    return dict(logical_edges=int(lengths.sum()), mean_literals=float(lengths.mean()),
                max_literals=int(lengths.max()), nonconstant_rules=int(nonconstant.sum()),
                distinct_nonconstant=int(np.unique(rules[:, nonconstant], axis=1).shape[1]),
                constant_rules=int((~nonconstant).sum()),
                cut_unique_fraction=float(np.mean([len(np.unique(cuts[:, j])) / len(cuts)
                                                   for j in range(cuts.shape[1])])),
                condition_occupied_fraction=float(((fractions > .05) & (fractions < .95)).mean()))


def worker(directory):
    import torch
    from analysis.eda import load_abalone
    from experiments.abalone_pure_rrl import save_graph, train_model
    from experiments.run_abalone import scores
    from models.rrl.abalone import RRL
    from models.rrl.abalone_refine import predict_refit

    torch.set_num_threads(2)
    directory = Path(directory).resolve()
    output = directory.parent.parent
    with (directory / 'worker.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if completed(directory):
            return
        spec = json.loads((directory / 'task.json').read_text())
        if digest(output / 'design.json') != spec['design_hash']:
            raise ValueError('Design changed while the job was running')
        design = json.loads((output / 'design.json').read_text())
        if digest(DATA) != design['data_sha256']:
            raise ValueError('Abalone data changed during this run')
        saved_splits = json.loads((output / 'splits.json').read_text())
        if hashlib.sha256(canonical(saved_splits).encode()).hexdigest() != design['split_sha256']:
            raise ValueError('Abalone splits changed during this run')
        for relative, expected in design['source_sha256'].items():
            if digest(ROOT / relative) != expected:
                raise ValueError(f'Source changed during this run: {relative}')
        split = saved_splits[spec['split']]
        frame = load_abalone()
        train = frame.iloc[split['train']]
        valid = frame.iloc[split['eval']]
        setting = spec['setting']
        config = model_config(setting, design['train'])
        model, state, args, head, trace = train_model(train, config, spec['seed'])
        if head['linear_weights'] or head['hinge_knots'] is not None or head.get('gates'):
            raise AssertionError('A pure-rule head is required')
        prediction = predict_refit(model, state, valid, head)
        metrics = scores(valid.Rings.to_numpy(float), prediction)
        with tempfile.TemporaryDirectory(prefix='fit-', dir=directory) as scratch:
            scratch = Path(scratch)
            checked, export_delta = save_graph(model, state, head, train, valid,
                                               scratch / 'rules')
            if not np.allclose(prediction, checked, rtol=0, atol=1e-6):
                raise AssertionError('Exported rules changed predictions')
            graph = json.loads((scratch / 'rules.json').read_text())
            metrics.update(diagnostics(graph, train))
            metrics['export_max_delta'] = export_delta
            metrics['selected_epoch'] = trace['selected_epoch']
            pd.DataFrame(dict(index=valid.index, Sex=valid.Sex, y_true=valid.Rings,
                              y_pred=prediction, residual=prediction-valid.Rings.to_numpy()))\
                .to_csv(scratch / 'predictions.csv', index=False, float_format='%.12g')
            save_model = spec['split'].startswith('outer_') or spec['split'] == 'full_fit'
            if save_model:
                torch.save(dict(model_state_dict=model.net.state_dict(), state=state,
                                rrl_args=args, config=config, head=head,
                                setting=setting, seed=spec['seed']), scratch / 'model.pth')
                saved = torch.load(scratch / 'model.pth', map_location='cpu', weights_only=False)
                restored = RRL(**saved['rrl_args'])
                restored.net.load_state_dict(saved['model_state_dict'])
                reload_delta = float(np.max(np.abs(prediction - predict_refit(
                    restored, saved['state'], valid, saved['head']))))
                if reload_delta > 1e-6:
                    raise AssertionError(f'Reloaded model changed predictions by {reload_delta}')
                metrics['reload_max_delta'] = reload_delta
            names = ['rules.json', 'rules.md', 'predictions.csv']
            if save_model:
                names.append('model.pth')
            for name in names:
                os.replace(scratch / name, directory / name)
        write_json(directory / 'result.json', dict(
            task_hash=digest(directory / 'task.json'), design_hash=spec['design_hash'],
            split=spec['split'], seed=spec['seed'], setting=setting, config=config,
            metrics=metrics, trace=trace,
            artifacts={name: digest(directory / name) for name in names},
            prediction_rows=len(valid)))


def status(output, phase, done, total):
    write_json(output / 'status.json', dict(phase=phase, completed=done, total=total,
                                           updated=time.strftime('%Y-%m-%d %H:%M:%S')))


def run_jobs(output, specs, phase, workers, max_attempts):
    directories = list(dict.fromkeys(ensure_job(output, spec) for spec in specs))
    pending = [directory for directory in directories if not completed(directory)]
    done = len(directories) - len(pending)
    status(output, phase, done, len(directories))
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
                        start_new_session=True, timeout=JOB_TIMEOUT_SECONDS,
                        check=False).returncode
                except subprocess.TimeoutExpired:
                    stream.write(f'Worker exceeded {JOB_TIMEOUT_SECONDS} seconds.\n')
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
                    status(output, phase, done, len(directories))
                    if done % 25 == 0 or done == len(directories):
                        print(f'{phase}: {done}/{len(directories)}', flush=True)
                    if not failed:
                        next_directory = next(iterator, None)
                        if next_directory is not None:
                            active[launch(pool, next_directory)] = next_directory
                elif attempts[directory] < max_attempts:
                    print(f'{phase}: retry {directory.name} ({attempts[directory]}/{max_attempts})',
                          flush=True)
                    active[launch(pool, directory)] = directory
                else:
                    failed.append(directory)
                    write_json(directory / 'failed.json', dict(
                        phase=phase, attempts=attempts[directory], last_exit_code=code))
        if failed:
            status(output, f'{phase}: failed', done, len(directories))
            raise RuntimeError(f'{len(failed)} job(s) failed after {max_attempts} attempts; '
                               f'see {failed[0]}')
    status(output, phase, len(directories), len(directories))


def scores(output, group, settings, design_hash):
    rows = []
    for setting in settings:
        results = [result_for(output, setting, split, seed, design_hash)
                   for split in inner_names(group) for seed in SEEDS]
        errors = np.asarray([row['metrics']['rmse'] for row in results])
        rows.append(dict(setting=setting, rmse=float(errors.mean()),
                         logical_edges=float(np.mean([
                             row['metrics']['logical_edges'] for row in results])),
                         paired_rmse=errors.tolist()))
    return rows


def choose(rows):
    best = min(row['rmse'] for row in rows)
    close = [row for row in rows if row['rmse'] - best <= .01]
    return min(close, key=lambda row: (row['logical_edges'], rows.index(row)))


def select_screen(output, design_hash):
    selected = {}
    detail = []
    for group in [*range(5), 'full']:
        baseline = scores(output, group, [BASE], design_hash)[0]
        winners, active = {}, {}
        for factor, values in OPTIONS.items():
            rows = scores(output, group, [one_factor(factor, value) for value in values],
                          design_hash)
            winner = choose(rows)
            paired = np.asarray(baseline['paired_rmse']) - np.asarray(winner['paired_rmse'])
            gain = baseline['rmse'] - winner['rmse']
            useful = (winner['setting'] != BASE and gain >= .01 and
                      int((paired > 0).sum()) >= 4)
            if factor == 'fanin' and winner['setting'] != BASE:
                useful |= (gain >= -.01 and winner['logical_edges'] <=
                           .75 * baseline['logical_edges'])
            winners[factor], active[factor] = winner['setting'], bool(useful)
            for row in rows:
                detail.append(dict(group=group, factor=factor,
                                   value=row['setting'][factor], rmse=row['rmse'],
                                   logical_edges=row['logical_edges'],
                                   job_setting=canonical(row['setting'])))
        selected[str(group)] = dict(base=BASE, winners=winners, active=active)
    write_json(output / 'screen_selection.json', selected)
    pd.DataFrame(detail).to_csv(output / 'screen_inner.csv', index=False)
    return selected


def grid_values(factor, winner):
    values = list(OPTIONS[factor])
    limit = dict(position=2, count=2, width=3, fanin=3, depth=2)[factor]
    picked = [BASE[factor]]
    if winner not in picked:
        picked.append(winner)
    nearby = sorted(values, key=lambda value: (abs(values.index(value) - values.index(winner)),
                                              values.index(value)))
    for value in nearby:
        if len(picked) >= limit:
            break
        if value not in picked:
            picked.append(value)
    return [value for value in values if value in picked]


def joint_settings(selection):
    levels = [grid_values(factor, selection['winners'][factor][factor])
              if selection['active'][factor] else [BASE[factor]] for factor in OPTIONS]
    settings = [dict(zip(OPTIONS, combination)) for combination in itertools.product(*levels)]
    settings += [dict(BASE, position=position, fanin=fanin)
                 for position, fanin in itertools.product(('quantile', 'tree'), (None, 8))]
    settings.extend(selection['winners'].values())
    return list({canonical(setting): setting for setting in settings}.values())


def specs_for_inner(groups, settings_by_group, design_hash):
    return [job_spec(setting, split, seed, design_hash)
            for group in groups for setting in settings_by_group[str(group)]
            for split in inner_names(group) for seed in SEEDS]


def select_joint(output, screen, design_hash):
    chosen, detail = {}, []
    for group in [*range(5), 'full']:
        rows = scores(output, group, joint_settings(screen[str(group)]), design_hash)
        winner = choose(rows)
        chosen[str(group)] = dict(setting=winner['setting'],
                                  mean_inner_rmse=winner['rmse'], candidates=len(rows))
        for row in rows:
            detail.append(dict(group=group, setting=canonical(row['setting']),
                               rmse=row['rmse'], logical_edges=row['logical_edges']))
    write_json(output / 'joint_selection.json', chosen)
    pd.DataFrame(detail).to_csv(output / 'joint_inner.csv', index=False)
    return chosen


def summarize_outer(output, screen, joint, design_hash):
    rows, predictions = [], []
    for fold in range(5):
        variants = [('A0', BASE)]
        variants.extend((f'A{i}', screen[str(fold)]['winners'][factor])
                        for i, factor in enumerate(OPTIONS, start=1))
        variants += [('tree_cap8', dict(BASE, position='tree', fanin=8)),
                     ('joint', joint[str(fold)]['setting'])]
        for stage, setting in variants:
            for seed in SEEDS:
                spec = job_spec(setting, f'outer_{fold}', seed, design_hash)
                directory = job_dir(output, spec)
                result = result_for(output, setting, f'outer_{fold}', seed, design_hash)
                rows.append(dict(stage=stage, fold=fold, seed=seed,
                                 setting=canonical(setting), job=str(directory.relative_to(output)),
                                 **result['metrics']))
                prediction = pd.read_csv(directory / 'predictions.csv')
                prediction.insert(0, 'stage', stage)
                prediction.insert(1, 'fold', fold)
                prediction.insert(2, 'seed', seed)
                predictions.append(prediction)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'outer_metrics.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / 'outer_predictions.csv',
                                                     index=False, float_format='%.12g')
    anchors = frame[frame.stage == 'A0'].set_index(['fold', 'seed'])
    deltas = []
    for row in frame[frame.stage != 'A0'].to_dict('records'):
        baseline = anchors.loc[(row['fold'], row['seed'])]
        deltas.append(dict(stage=row['stage'], fold=row['fold'], seed=row['seed'],
                           rmse_delta=row['rmse'] - baseline['rmse'],
                           mae_delta=row['mae'] - baseline['mae'],
                           logical_edges_delta=row['logical_edges'] - baseline['logical_edges']))
    pd.DataFrame(deltas).to_csv(output / 'paired_deltas.csv', index=False)
    summary = frame.groupby('stage').agg(
        rmse=('rmse', 'mean'), mae=('mae', 'mean'), r2=('r2', 'mean'),
        tail_mae=('tail_mae', 'mean'), logical_edges=('logical_edges', 'mean'),
        mean_literals=('mean_literals', 'mean'))
    summary.to_csv(output / 'summary.csv')
    return summary


def summarize_jobs(output):
    rows = []
    for path in (output / 'jobs').glob('*/result.json'):
        directory = path.parent
        if not completed(directory):
            continue
        result = json.loads(path.read_text())
        rows.append(dict(job=directory.name, split=result['split'], seed=result['seed'],
                         setting=canonical(result['setting']),
                         predictions=str((directory / 'predictions.csv').relative_to(output)),
                         rules=str((directory / 'rules.json').relative_to(output)),
                         **result['metrics']))
    pd.DataFrame(rows).to_csv(output / 'all_jobs.csv', index=False)


def pipeline(output, workers, max_attempts):
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'runner.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another Abalone-v3 runner is active in {output}') from exc
        write_json(output / 'runner.pid', dict(pid=os.getpid()))
        design_hash = install_design(output)
        groups = [*range(5), 'full']
        screen_settings = {
            str(group): list({canonical(setting): setting for setting in
                              [BASE] + [one_factor(factor, value)
                                        for factor, values in OPTIONS.items()
                                        for value in values]}.values())
            for group in groups
        }
        run_jobs(output, specs_for_inner(groups, screen_settings, design_hash),
                 'screen inner', workers, max_attempts)
        screen = select_screen(output, design_hash)
        grids = {str(group): joint_settings(screen[str(group)]) for group in groups}
        write_json(output / 'joint_grid.json', grids)
        run_jobs(output, specs_for_inner(groups, grids, design_hash),
                 'joint inner', workers, max_attempts)
        joint = select_joint(output, screen, design_hash)
        outer_specs = [job_spec(setting, f'outer_{fold}', seed, design_hash)
                       for fold in range(5) for seed in SEEDS
                       for setting in [BASE, *screen[str(fold)]['winners'].values(),
                                       dict(BASE, position='tree', fanin=8),
                                       joint[str(fold)]['setting']]]
        run_jobs(output, outer_specs, 'outer evaluation', workers, max_attempts)
        final_setting = joint['full']['setting']
        final_spec = job_spec(final_setting, 'full_fit', 314, design_hash)
        run_jobs(output, [final_spec], 'full-data model', workers, max_attempts)
        final_dir = job_dir(output, final_spec)
        for source, target in (('model.pth', 'final_model.pth'),
                               ('rules.json', 'final_rules.json'),
                               ('rules.md', 'final_rules.md')):
            shutil.copy2(final_dir / source, output / target)
        write_json(output / 'final_config.json', dict(
            setting=final_setting, config=model_config(final_setting), seed=314,
            model_file='final_model.pth', rules_file='final_rules.json',
            note='The full-data model has no independent test score.'))
        summary = summarize_outer(output, screen, joint, design_hash)
        summarize_jobs(output)
        status(output, 'complete', 1, 1)
        print(summary.round(4).to_string(), flush=True)


def available_workers():
    cpus = os.cpu_count() or 2
    try:
        memory = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True))
        memory_limit = max(1, memory // (3 * 1024 ** 3))
    except (OSError, ValueError, subprocess.CalledProcessError):
        memory_limit = 4
    return max(1, min(6, cpus // 2, memory_limit))


def runner_active(output):
    if not output.exists():
        return False
    with (output / 'runner.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(lock, fcntl.LOCK_UN)
    return False


def main():
    parser = argparse.ArgumentParser(description='Abalone-v3 disk-backed RRL experiment')
    parser.add_argument('action', choices=('start', 'run', 'status', 'worker'))
    parser.add_argument('job', nargs='?', type=Path)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--max-attempts', type=int, default=3)
    args = parser.parse_args()
    output = args.output.resolve()
    workers = args.workers if args.workers is not None else (
        available_workers() if args.action in ('start', 'run') else 1)
    if args.action == 'worker':
        if args.job is None:
            parser.error('worker requires a job directory')
        worker(args.job)
    elif args.action == 'status':
        pid_path = output / 'runner.pid'
        pid = json.loads(pid_path.read_text())['pid'] if pid_path.exists() else None
        print(f'runner: {"active" if runner_active(output) else "stopped"}'
              + (f' (last pid {pid})' if pid is not None else ''))
        for name in ('runner.pid', 'status.json'):
            path = output / name
            print(f'{name}: {path.read_text().strip() if path.exists() else "not created"}')
        print(f'log: {output / "runner.log"}')
    elif args.action == 'start':
        if workers < 1 or args.max_attempts < 1:
            parser.error('workers and max-attempts must be positive')
        output.mkdir(parents=True, exist_ok=True)
        if runner_active(output):
            raise RuntimeError(f'Another Abalone-v3 runner is active in {output}')
        with (output / 'runner.log').open('a') as stream:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), 'run',
                 '--output', str(output), '--workers', str(workers),
                 '--max-attempts', str(args.max_attempts)],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
        print(f'Abalone-v3 started: pid={process.pid}, workers={workers}; '
              f'status: .venv/bin/python experiments/abalone_v3.py status')
    else:
        if workers < 1 or args.max_attempts < 1:
            parser.error('workers and max-attempts must be positive')
        pipeline(output, workers, args.max_attempts)


if __name__ == '__main__':
    main()
