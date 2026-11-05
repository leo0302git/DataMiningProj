"""Small checks for unattended v4 handoff and checkpoint safety."""

import json

from experiments import run_v4_supervisor as supervisor


def test_finished_needs_complete_status_and_final_artifacts(tmp_path):
    (tmp_path / 'status.json').write_text(json.dumps({'phase': 'complete'}))
    assert not supervisor.finished(tmp_path)
    (tmp_path / 'summary.csv').write_text('metric,value\n')
    (tmp_path / 'final_model.pth').write_bytes(b'model')
    assert supervisor.finished(tmp_path)
    (tmp_path / 'status.json').write_text(json.dumps({'phase': 'repeated inner grid'}))
    assert not supervisor.finished(tmp_path)


def test_abalone_starts_with_twelve_workers():
    assert supervisor.STAGES[1][0] == 'abalone'
    assert supervisor.STAGES[1][-1] == 12


def test_failed_runner_is_retried_only_three_times(tmp_path, monkeypatch):
    class FailedProcess:
        returncode = 1

        def poll(self):
            return 1

    launches = []
    monkeypatch.setattr(supervisor, 'STATUS', tmp_path / 'supervisor.json')
    monkeypatch.setattr(supervisor, 'power_is_ac', lambda: True)
    monkeypatch.setattr(supervisor, 'storage_ok', lambda: (True, 'ok'))
    monkeypatch.setattr(supervisor, 'finished', lambda output: False)
    monkeypatch.setattr(supervisor.time, 'sleep', lambda seconds: None)
    monkeypatch.setattr(supervisor.subprocess, 'Popen',
                        lambda command, **kwargs: launches.append(command) or FailedProcess())
    assert not supervisor.run_stage('dia', tmp_path / 'runner.py', tmp_path / 'output', 12)
    assert len(launches) == 3
    assert all(command[-4:] == ['--workers', '12', '--max-attempts', '3']
               for command in launches)
    launches.clear()
    assert not supervisor.run_stage('abalone', tmp_path / 'runner.py',
                                    tmp_path / 'output', 12)
    assert [command[-3] for command in launches] == ['12', '6', '6']


def test_safe_stop_waits_for_children_before_terminating(monkeypatch):
    class Process:
        pid = 123

        def __init__(self):
            self.signals = []

        def poll(self):
            return None

        def send_signal(self, value):
            self.signals.append(value)

        def wait(self, timeout=None):
            return 0

    process = Process()
    monkeypatch.setattr(supervisor, 'live_children', lambda pid: [])
    supervisor.stop_after_current_jobs(process)
    assert process.signals == [supervisor.signal.SIGSTOP, supervisor.signal.SIGTERM]
