"""DIA-v3: one fixed RRL anchor, five independent structure comparisons, then a grid.

Run ``.venv/bin/python experiments/dia_v3.py start`` from the project directory.
Each fit is a disk-backed job; completed jobs are reused after interruption.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'models/rrl'))

DATA = ROOT / 'models/rrl/dataset/dia.data'
INFO = ROOT / 'models/rrl/dataset/dia.info'
DEFAULT_OUTPUT = ROOT / 'results/dia/v3'
SEEDS = (314, 2718)
BASE = dict(position='random', count=5, width=32, fanin=None, depth=1)
OPTIONS = {
    'position': ('random', 'quantile', 'supervised'),
    'count': (3, 5, 7, 10, 20),
    'width': (16, 24, 32, 48, 64),
    'fanin': (None, 8, 12, 16, 24),
    'depth': (1, 2, 3),
}
TRAIN = dict(learning_rate=.005, weight_decay=0., weighted=False,
             alpha=.999, beta=8, gamma=3, epochs=160,
             temperature=1., use_not=False)
JOB_TIMEOUT_SECONDS = 3600
SOURCES = (
    Path(__file__), ROOT / 'models/rrl/optimize_dia.py',
    ROOT / 'models/rrl/rrl/models.py', ROOT / 'models/rrl/rrl/components.py',
    ROOT / 'models/rrl/rrl/utils.py', ROOT / 'models/rrl/abalone.py',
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
    config = dict(TRAIN if train is None else train, threshold=setting['position'],
                  structure='@'.join([str(setting['count'])] +
                                     [str(setting['width'])] * setting['depth']))
    return config


def one_factor(factor, value):
    return dict(BASE, **{factor: value})


def build_splits(labels):
    indices = np.arange(len(labels))
    splits = {}
    outer = StratifiedKFold(5, shuffle=True, random_state=0)
    for fold, (train, test) in enumerate(outer.split(indices, labels)):
        splits[f'outer_{fold}'] = dict(train=train.tolist(), eval=test.tolist())
        inner = StratifiedKFold(3, shuffle=True, random_state=100 + fold)
        for part, (tr, va) in enumerate(inner.split(train, labels[train])):
            splits[f'inner_{fold}_{part}'] = dict(
                train=train[tr].tolist(), eval=train[va].tolist())
    inner = StratifiedKFold(3, shuffle=True, random_state=2026)
    for part, (train, valid) in enumerate(inner.split(indices, labels)):
        splits[f'full_inner_{part}'] = dict(
            train=train.tolist(), eval=valid.tolist())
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
        names = ['predictions.csv', 'rules.txt']
        if spec['split'].startswith('outer_') or spec['split'] == 'full_fit':
            names.append('model.pth')
        artifacts = result['artifacts']
        return (result['design_hash'] == spec['design_hash'] and
                result['task_hash'] == digest(directory / 'task.json') and
                set(artifacts) == set(names) and
                all((directory / name).is_file() and
                    digest(directory / name) == artifacts[name] for name in names) and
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
    from rrl.utils import read_csv

    X, y, _, _ = read_csv(DATA, INFO)
    labels = y.iloc[:, 0].to_numpy()
    splits = build_splits(labels)
    design = dict(
        name='DIA-v3', data_sha256=digest(DATA), info_sha256=digest(INFO),
        split_sha256=hashlib.sha256(canonical(splits).encode()).hexdigest(),
        source_sha256={str(path.relative_to(ROOT)): digest(path) for path in SOURCES},
        base=BASE, options=OPTIONS, train=TRAIN, seeds=SEEDS,
        outer='StratifiedKFold(5, shuffle=True, random_state=0)',
        inner='StratifiedKFold(3, shuffle=True, random_state=100+outer_fold)',
        full_inner='StratifiedKFold(3, shuffle=True, random_state=2026)',
        selection='mean inner positive F1; within 0.005, prefer fewer used edges',
        grid_gate='paired inner F1 gain >= 0.01 in at least 3/6 fits; '
                  'fanin also enters for >=20% fewer edges with F1 loss <=0.005',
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


def worker(directory):
    import torch
    from models.rrl.optimize_dia import evaluate, fit_model, rule_complexity
    from rrl.utils import read_csv
    from rrl.models import RRL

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
        if digest(DATA) != design['data_sha256'] or digest(INFO) != design['info_sha256']:
            raise ValueError('DIA data changed during this run')
        saved_splits = json.loads((output / 'splits.json').read_text())
        if hashlib.sha256(canonical(saved_splits).encode()).hexdigest() != design['split_sha256']:
            raise ValueError('DIA splits changed during this run')
        for relative, expected in design['source_sha256'].items():
            if digest(ROOT / relative) != expected:
                raise ValueError(f'Source changed during this run: {relative}')
        split = saved_splits[spec['split']]
        X, y, features, _ = read_csv(DATA, INFO)
        setting = spec['setting']
        config = model_config(setting, design['train'])
        train = np.asarray(split['train'], dtype=int)
        valid = np.asarray(split['eval'], dtype=int)
        model, encoder, train_loader, valid_loader = fit_model(
            X, y, features, train, valid, config, spec['seed'],
            paired_initialization=True, max_fanin=setting['fanin'])
        truth, logits = model.predict(valid_loader)
        _, hard_logits = model.predict(valid_loader, binarized=True)
        predicted = logits.argmax(axis=1)
        learned_temperature = float(torch.exp(model.net.t.detach()).item())
        if not np.isfinite(learned_temperature) or learned_temperature <= 0:
            raise ValueError(f'Invalid learned temperature: {learned_temperature}')
        scaled_difference = (logits[:, 1] - logits[:, 0]) / learned_temperature
        probability = 1 / (1 + np.exp(-np.clip(scaled_difference, -35, 35)))
        metrics = {key: float(value) for key, value in
                   evaluate(truth, predicted, probability).items()}
        metrics['learned_temperature'] = learned_temperature
        metrics['hard_logit_max_delta'] = float(np.max(np.abs(logits - hard_logits)))
        metrics['hard_edges_all_nodes'] = int(model.edge_penalty().item())
        metrics['tp'] = int(np.sum((truth == 1) & (predicted == 1)))
        metrics['tn'] = int(np.sum((truth == 0) & (predicted == 0)))
        metrics['fp'] = int(np.sum((truth == 0) & (predicted == 1)))
        metrics['fn'] = int(np.sum((truth == 1) & (predicted == 0)))
        layer = model.net.layer_list[0]
        cuts = layer.cl.detach().cpu().numpy()
        values = train_loader.dataset.tensors[0][:, layer.disc_num:].numpy()
        fractions = (values[:, None, :] > cuts[None, :, :]).mean(axis=0)
        metrics['cut_unique_fraction'] = float(np.mean([
            len(np.unique(cuts[:, column])) / cuts.shape[0]
            for column in range(cuts.shape[1])]))
        metrics['condition_occupied_fraction'] = float(
            ((fractions > .05) & (fractions < .95)).mean())
        with tempfile.TemporaryDirectory(prefix='fit-', dir=directory) as scratch:
            scratch = Path(scratch)
            metrics['rule_count'], metrics['used_edges'] = rule_complexity(
                model, encoder, train_loader, scratch / 'rules.txt')
            pd.DataFrame(dict(
                index=valid, y_true=truth, y_pred=predicted,
                logit_negative=logits[:, 0], logit_positive=logits[:, 1],
                hard_logit_negative=hard_logits[:, 0],
                hard_logit_positive=hard_logits[:, 1],
                positive_probability=probability,
            )).to_csv(scratch / 'predictions.csv', index=False, float_format='%.10g')
            save_model = spec['split'].startswith('outer_') or spec['split'] == 'full_fit'
            if save_model:
                rrl_args = dict(
                    dim_list=[(encoder.discrete_flen, encoder.continuous_flen),
                              *map(int, config['structure'].split('@')),
                              len(encoder.y_fname)],
                    use_not=config['use_not'], use_skip=False, use_nlaf=True,
                    alpha=config['alpha'], beta=config['beta'], gamma=config['gamma'],
                    temperature=config['temperature'])
                torch.save(dict(model_state_dict=model.net.state_dict(),
                                rrl_args=rrl_args, max_fanin=setting['fanin'], config=config,
                                setting=setting, seed=spec['seed'],
                                feature_names=encoder.X_fname,
                                label_names=encoder.y_fname,
                                mean=encoder.mean.to_dict(), std=encoder.std.to_dict()),
                           scratch / 'model.pth')
                saved = torch.load(scratch / 'model.pth', map_location='cpu', weights_only=False)
                restored = RRL(device_id='cpu', distributed=False, is_rank0=False,
                               cut_points=saved['model_state_dict']['layer_list.0.cl'],
                               **saved['rrl_args'])
                restored.net.load_state_dict(saved['model_state_dict'])
                _, restored_logits = restored.predict(valid_loader, binarized=True)
                reload_delta = float(np.max(np.abs(hard_logits - restored_logits)))
                if reload_delta > 1e-7:
                    raise AssertionError(f'Reloaded hard logits changed by {reload_delta}')
                metrics['reload_hard_logit_max_delta'] = reload_delta
            for name in ('rules.txt', 'predictions.csv') + (('model.pth',) if save_model else ()):
                os.replace(scratch / name, directory / name)
        artifacts = {name: digest(directory / name) for name in
                     ('rules.txt', 'predictions.csv') + (('model.pth',) if save_model else ())}
        write_json(directory / 'result.json', dict(
            task_hash=digest(directory / 'task.json'), design_hash=spec['design_hash'],
            split=spec['split'], seed=spec['seed'], setting=setting,
            config=config, metrics=metrics, artifacts=artifacts,
            prediction_rows=len(valid),
            prediction_file=str(directory / 'predictions.csv'),
            rule_file=str(directory / 'rules.txt'),
            model_file=str(directory / 'model.pth') if save_model else None,
        ))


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
        f1 = np.asarray([row['metrics']['positive_f1'] for row in results])
        rows.append(dict(setting=setting, positive_f1=float(f1.mean()),
                         used_edges=float(np.mean([
                             row['metrics']['used_edges'] for row in results])),
                         paired_f1=f1.tolist()))
    return rows


def choose(rows):
    best = max(row['positive_f1'] for row in rows)
    close = [row for row in rows if best - row['positive_f1'] <= .005]
    return min(close, key=lambda row: (row['used_edges'], rows.index(row)))


def select_screen(output, design_hash):
    selected = {}
    detail = []
    for group in [*range(5), 'full']:
        baseline = scores(output, group, [BASE], design_hash)[0]
        stages = {}
        active = {}
        for factor, values in OPTIONS.items():
            rows = scores(output, group, [one_factor(factor, value) for value in values],
                          design_hash)
            winner = choose(rows)
            gains = np.asarray(winner['paired_f1']) - np.asarray(baseline['paired_f1'])
            delta = winner['positive_f1'] - baseline['positive_f1']
            useful = (winner['setting'] != BASE and delta >= .01 and
                      int((gains > 0).sum()) >= 3)
            if factor == 'fanin' and winner['setting'] != BASE:
                useful |= (delta >= -.005 and winner['used_edges'] <=
                           .8 * baseline['used_edges'])
            stages[factor] = winner['setting']
            active[factor] = bool(useful)
            for row in rows:
                detail.append(dict(group=group, factor=factor,
                                   value=row['setting'][factor],
                                   positive_f1=row['positive_f1'],
                                   used_edges=row['used_edges'],
                                   job_setting=canonical(row['setting'])))
        selected[str(group)] = dict(base=BASE, winners=stages, active=active)
    write_json(output / 'screen_selection.json', selected)
    pd.DataFrame(detail).to_csv(output / 'screen_inner.csv', index=False)
    return selected


def grid_values(factor, winner):
    values = list(OPTIONS[factor])
    base = BASE[factor]
    if factor == 'position':
        return values
    limit = dict(count=3, width=4, fanin=3, depth=2)[factor]
    picked = [base]
    if winner not in picked:
        picked.append(winner)
    nearby = sorted(values, key=lambda value: (abs(values.index(value) -
                                               values.index(winner)), values.index(value)))
    for value in nearby:
        if len(picked) == limit:
            break
        if value not in picked:
            picked.append(value)
    return [value for value in values if value in picked]


def joint_settings(selection):
    levels = [grid_values(factor, selection['winners'][factor][factor])
              if selection['active'][factor] else [BASE[factor]]
              for factor in OPTIONS]
    settings = [dict(zip(OPTIONS, combination)) for combination in itertools.product(*levels)]
    settings.extend(selection['winners'].values())
    settings.append(BASE)
    return list({canonical(setting): setting for setting in settings}.values())


def specs_for_inner(groups, settings_by_group, design_hash):
    return [job_spec(setting, split, seed, design_hash)
            for group in groups for setting in settings_by_group[str(group)]
            for split in inner_names(group) for seed in SEEDS]


def select_joint(output, selected, design_hash):
    chosen = {}
    detail = []
    for group in [*range(5), 'full']:
        rows = scores(output, group, joint_settings(selected[str(group)]), design_hash)
        winner = choose(rows)
        chosen[str(group)] = dict(setting=winner['setting'],
                                  mean_inner_positive_f1=winner['positive_f1'],
                                  candidates=len(rows))
        for row in rows:
            detail.append(dict(group=group, setting=canonical(row['setting']),
                               positive_f1=row['positive_f1'],
                               used_edges=row['used_edges']))
    write_json(output / 'joint_selection.json', chosen)
    pd.DataFrame(detail).to_csv(output / 'joint_inner.csv', index=False)
    return chosen


def summarize_outer(output, screen, joint, design_hash):
    rows = []
    for fold in range(5):
        selected = screen[str(fold)]
        variants = [('DIA0', BASE)]
        variants.extend((f'DIA{i}', selected['winners'][factor])
                        for i, factor in enumerate(OPTIONS, start=1))
        variants.append(('joint', joint[str(fold)]['setting']))
        for stage, setting in variants:
            for seed in SEEDS:
                spec = job_spec(setting, f'outer_{fold}', seed, design_hash)
                result = result_for(output, setting, f'outer_{fold}', seed, design_hash)
                rows.append(dict(stage=stage, fold=fold, seed=seed,
                                 setting=canonical(setting),
                                 job=str(job_dir(output, spec).relative_to(output)),
                                 **result['metrics']))
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'outer_metrics.csv', index=False)
    anchors = frame[frame.stage == 'DIA0'].set_index(['fold', 'seed'])
    deltas = []
    for row in frame[frame.stage != 'DIA0'].to_dict('records'):
        base = anchors.loc[(row['fold'], row['seed'])]
        deltas.append(dict(stage=row['stage'], fold=row['fold'], seed=row['seed'],
                           positive_f1_delta=row['positive_f1'] - base['positive_f1'],
                           macro_f1_delta=row['macro_f1'] - base['macro_f1'],
                           used_edges_delta=row['used_edges'] - base['used_edges']))
    pd.DataFrame(deltas).to_csv(output / 'paired_deltas.csv', index=False)
    summary = frame.groupby('stage').agg(
        positive_f1=('positive_f1', 'mean'),
        macro_f1=('macro_f1', 'mean'),
        balanced_accuracy=('balanced_accuracy', 'mean'),
        precision=('positive_precision', 'mean'),
        recall=('positive_recall', 'mean'),
        used_edges=('used_edges', 'mean'))
    summary.to_csv(output / 'summary.csv')
    return summary


def summarize_jobs(output):
    rows = []
    for path in (output / 'jobs').glob('*/result.json'):
        directory = path.parent
        if not completed(directory):
            continue
        result = json.loads(path.read_text())
        rows.append(dict(job=directory.name, split=result['split'],
                         seed=result['seed'], setting=canonical(result['setting']),
                         predictions=str((directory / 'predictions.csv').relative_to(output)),
                         rules=str((directory / 'rules.txt').relative_to(output)),
                         **result['metrics']))
    pd.DataFrame(rows).to_csv(output / 'all_jobs.csv', index=False)


def pipeline(output, workers, max_attempts):
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'runner.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another DIA-v3 runner is active in {output}') from exc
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
                                       joint[str(fold)]['setting']]]
        run_jobs(output, outer_specs, 'outer evaluation', workers, max_attempts)
        final_setting = joint['full']['setting']
        run_jobs(output, [job_spec(final_setting, 'full_fit', 314, design_hash)],
                 'full-data model', workers, max_attempts)
        write_json(output / 'final_config.json', dict(
            setting=final_setting, config=model_config(final_setting), seed=314,
            model_job=str(job_dir(output, job_spec(
                final_setting, 'full_fit', 314, design_hash)).relative_to(output)),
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
    parser = argparse.ArgumentParser(description='DIA-v3 disk-backed RRL experiment')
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
            raise RuntimeError(f'Another DIA-v3 runner is active in {output}')
        with (output / 'runner.log').open('a') as stream:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), 'run',
                 '--output', str(output), '--workers', str(workers),
                 '--max-attempts', str(args.max_attempts)],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
        print(f'DIA-v3 started: pid={process.pid}, workers={workers}; '
              f'status: .venv/bin/python experiments/dia_v3.py status')
    else:
        if workers < 1 or args.max_attempts < 1:
            parser.error('workers and max-attempts must be positive')
        pipeline(output, workers, args.max_attempts)


if __name__ == '__main__':
    main()
