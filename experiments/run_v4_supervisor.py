"""Run DIA-v4 then Abalone-v4 unattended, reusing their disk checkpoints."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
LOG = RESULTS / 'v4_supervisor.log'
STATUS = RESULTS / 'v4_supervisor.json'
LOCK = RESULTS / 'v4_supervisor.lock'
STAGES = (
    ('dia', ROOT / 'experiments/dia_v4.py', RESULTS / 'dia/v4', 12),
    ('abalone', ROOT / 'experiments/abalone_v4.py', RESULTS / 'abalone/v4', 12),
)
POLL_SECONDS = 30
STALL_SECONDS = 30 * 60
MIN_FREE_BYTES = 100 * 1024 ** 3
MAX_V4_BYTES = 40 * 1024 ** 3


def record(stage, state, message):
    entry = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), stage=stage,
                 state=state, message=message)
    temporary = STATUS.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(entry, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, STATUS)
    print(f"{entry['time']} {stage}: {state}: {message}", flush=True)


def power_is_ac():
    try:
        return 'AC Power' in subprocess.check_output(['pmset', '-g', 'batt'], text=True)
    except (OSError, subprocess.CalledProcessError):
        return False


def storage_ok():
    if shutil.disk_usage(ROOT).free < MIN_FREE_BYTES:
        return False, 'free disk space fell below 100 GiB'
    paths = [RESULTS / 'dia/v4', RESULTS / 'abalone/v4']
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        try:
            output = subprocess.check_output(['du', '-sk', *existing], text=True,
                                             stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            pass  # Active workers can remove temporary files during du; free-space check still applies.
        else:
            used = sum(int(line.split()[0]) for line in output.splitlines()) * 1024
            if used > MAX_V4_BYTES:
                return False, 'combined v4 results exceeded 40 GiB'
    return True, 'storage within limits'


def live_children(parent_pid):
    output = subprocess.check_output(['ps', '-axo', 'pid=,ppid=,stat='], text=True)
    children = []
    for line in output.splitlines():
        pid, ppid, state = line.split()[:3]
        if int(ppid) == parent_pid and not state.startswith('Z'):
            children.append(int(pid))
    return children


def stop_after_current_jobs(process):
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGSTOP)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline and live_children(process.pid):
        time.sleep(2)
    remaining = live_children(process.pid)
    for pid in remaining:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.send_signal(signal.SIGKILL)
        process.wait()


def finished(output):
    path = output / 'status.json'
    if not path.exists():
        return False
    status = json.loads(path.read_text())
    return (status['phase'] == 'complete' and
            (output / 'summary.csv').is_file() and
            (output / 'final_model.pth').is_file())


def run_stage(name, script, output, workers):
    if finished(output):
        record(name, 'complete', 'verified existing final results')
        return True
    output.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        if not power_is_ac():
            record(name, 'paused', 'AC power lost; resume after reconnecting power')
            return False
        ok, reason = storage_ok()
        if not ok:
            record(name, 'paused', reason)
            return False
        active_workers = 6 if name == 'abalone' and attempt > 1 else workers
        command = [sys.executable, str(script), 'run', '--output', str(output),
                   '--workers', str(active_workers), '--max-attempts', '3']
        record(name, 'running', f'attempt {attempt}/3, workers={active_workers}')
        with (output / 'runner.log').open('a') as stream:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            last_change = time.monotonic()
            last_mtime = None
            last_storage_check = 0.0
            stopped_reason = None
            while process.poll() is None:
                time.sleep(POLL_SECONDS)
                status_path = output / 'status.json'
                mtime = status_path.stat().st_mtime_ns if status_path.exists() else None
                if mtime != last_mtime:
                    last_mtime, last_change = mtime, time.monotonic()
                if not power_is_ac():
                    stopped_reason = 'AC power lost'
                if time.monotonic() - last_storage_check > 300:
                    last_storage_check = time.monotonic()
                    ok, reason = storage_ok()
                    if not ok:
                        stopped_reason = reason
                if stopped_reason:
                    stop_after_current_jobs(process)
                    record(name, 'paused', stopped_reason)
                    return False
                if time.monotonic() - last_change > STALL_SECONDS:
                    stopped_reason = 'no progress update for 30 minutes'
                    stop_after_current_jobs(process)
                    break
            if process.returncode == 0 and finished(output):
                record(name, 'complete', 'summary and final model verified')
                return True
            record(name, 'retry', f'attempt {attempt}/3 exited {process.returncode}; '
                   f'{stopped_reason or "see runner.log"}')
        time.sleep(30)
    record(name, 'failed', 'three runner attempts exhausted; continuing to next task')
    return False


def run():
    RESULTS.mkdir(exist_ok=True)
    with LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not power_is_ac():
            record('supervisor', 'paused', 'connect AC power before starting')
            return 1
        caffeinate = subprocess.Popen(['caffeinate', '-dimsu', '-w', str(os.getpid())],
                                      stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL)
        try:
            outcomes = [run_stage(*stage) for stage in STAGES]
        finally:
            if caffeinate.poll() is None:
                caffeinate.terminate()
                caffeinate.wait(timeout=5)
        record('supervisor', 'complete' if all(outcomes) else 'partial',
               f'DIA={outcomes[0]}, Abalone={outcomes[1]}')
        return 0 if all(outcomes) else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('start', 'run', 'status', 'check'))
    args = parser.parse_args()
    if args.action == 'status':
        print(STATUS.read_text() if STATUS.exists() else 'not started')
        return 0
    if args.action == 'check':
        ok, reason = storage_ok()
        print(f'AC power: {power_is_ac()}; {reason}; stages: '
              + ', '.join(f'{name} ({workers} workers)' for name, _, _, workers in STAGES))
        return 0 if ok and power_is_ac() else 1
    if args.action == 'run':
        return run()
    RESULTS.mkdir(exist_ok=True)
    with LOG.open('a') as stream:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'run'],
                                   cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    time.sleep(1)
    if process.poll() is not None:
        print(LOG.read_text()[-2000:])
        return 1
    print(f'V4 supervisor started: pid={process.pid}; log={LOG}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
