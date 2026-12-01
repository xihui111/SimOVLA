"""Fake-clock budget and tiny CPU/subprocess watchdog tests; no rented compute."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import signal
import tarfile
import hashlib

import pytest

from resource_budget import BudgetExceeded, BudgetGuard, BudgetSession, load_state, resolve_reference
from flowvla_rl.interaction_accounting import InteractionLedger


class Clock:
    def __init__(self):
        self.value = 100.
    def __call__(self):
        return self.value


def limits(**changes):
    return dict(max_wall_s=100., max_cost_cny=10., reserve_s=5.,
                max_groups=3, max_episodes=12, max_steps=24, **changes)


def policy(**changes):
    values = limits()
    values.update(changes)
    return values


def session(tmp_path, clock, *, reference=None, rate=36., bound=None, output='job', required=False):
    return BudgetSession(tmp_path/'budgets', limits=bound or limits(), rate=rate,
        command=[sys.executable, '-c', 'pass'], output=tmp_path/output,
        reference=reference, require_interactions=required, clock=clock)


def group(ledger, attempt, *, steps=1):
    g = ledger.group(logical_attempt=attempt, logical_episode_start=(attempt-1)*4, group_size=4)
    g.started()
    for i in range(4):
        ep = g.episode(i)
        for _ in range(steps):
            ep.before_step()
            ep.after_step()
        ep.completed(steps)
    g.collected()
    g.accepted()


def test_wall_and_rates_accumulate_across_failed_and_successful_segments(tmp_path):
    clock = Clock()
    first = session(tmp_path, clock)
    reference = first.reference()
    clock.value += 40
    state = first.finish(child_code=7)
    first.close()
    assert state['segments'][0]['wall_s'] == 40
    assert state['segments'][0]['estimated_compute_cny'] == pytest.approx(.4)
    second = session(tmp_path, clock, reference=reference, rate=72., output='resume')
    assert second.guard.remaining()['training_s'] == pytest.approx(45)
    clock.value += 20
    state = second.finish(child_code=0)
    second.close()
    assert sum(s['wall_s'] for s in state['segments']) == 60
    assert sum(s['estimated_compute_cny'] for s in state['segments']) == pytest.approx(.8)


@pytest.mark.parametrize('kind,change,advance,reason', [
    ('wall', {}, 96., 'cumulative_wall_limit'),
    ('cost', {'max_cost_cny': .5}, 46., 'estimated_cost_limit'),
])
def test_first_limit_stops_with_reserved_teardown_budget(tmp_path, kind, change, advance, reason):
    clock = Clock()
    budget = session(tmp_path, clock, bound=policy(**change))
    clock.value += advance
    with pytest.raises(BudgetExceeded, match=reason):
        budget.guard.check()
    state = budget.finish(child_code=1, stop_reason=reason)
    budget.close()
    assert state['segments'][0]['wall_s'] == advance


def test_limits_cannot_be_relaxed_and_unknown_parent_loss_is_not_zero(tmp_path):
    clock = Clock()
    first = session(tmp_path, clock)
    reference = first.reference()
    first.close()  # a killed supervisor cannot invent an end timestamp
    with pytest.raises(ValueError, match='unfinished/unknown'):
        session(tmp_path, clock, reference=reference, output='lost')
    data = load_state(reference['session_path'])
    assert data['active'] is not None and data['segments'] == []


def test_frozen_limits_no_new_allowance_on_resume(tmp_path):
    clock = Clock()
    first = session(tmp_path, clock)
    reference = first.reference()
    clock.value += 80
    first.finish(child_code=0)
    first.close()
    with pytest.raises(ValueError, match='frozen limits'):
        session(tmp_path, clock, reference=reference, bound=policy(max_wall_s=200), output='bad')
    resumed = session(tmp_path, clock, reference=reference, output='good')
    assert resumed.guard.remaining()['training_s'] == 5
    resumed.finish(child_code=0)
    resumed.close()


@pytest.mark.parametrize('rate', [None, -1., float('nan'), float('inf')])
def test_unverified_or_invalid_rate_is_rejected_before_child(tmp_path, rate):
    with pytest.raises(ValueError, match='explicit nonnegative'):
        session(tmp_path, Clock(), rate=rate)


def test_local_zero_rate_is_an_explicit_estimate_not_a_bill(tmp_path):
    clock = Clock()
    budget = session(tmp_path, clock, rate=0., bound=policy(max_cost_cny=0.))
    clock.value += 10
    budget.guard.check()
    state = budget.finish(child_code=0)
    budget.close()
    assert state['segments'][0]['estimated_compute_cny'] == 0


@pytest.mark.parametrize('cap,kind', [('max_groups', 'group'), ('max_episodes', 'episode'), ('max_steps', 'step')])
def test_physical_limits_are_checked_before_the_next_request(tmp_path, cap, kind):
    clock = Clock()
    bound = policy(**{cap: 1 if kind == 'group' else 4})
    budget = session(tmp_path, clock, bound=bound, required=True)
    ledger = InteractionLedger(tmp_path/'interactions', contract={'seed':17}, run_dir=tmp_path/'run', budget_guard=budget.guard)
    if kind in ('group', 'episode'):
        group(ledger, 1)
        g = ledger.group(logical_attempt=2, logical_episode_start=4, group_size=4)
        if kind == 'group':
            with pytest.raises(BudgetExceeded, match='physical_groups'):
                g.started()
        else:
            g.started()
            with pytest.raises(BudgetExceeded, match='physical_episodes') as failure:
                g.episode(0)
            g.aborted(failure.value)
    else:
        g = ledger.group(logical_attempt=1, logical_episode_start=0, group_size=4)
        g.started()
        ep = g.episode(0)
        for _ in range(4):
            ep.before_step()
            ep.after_step()
        with pytest.raises(BudgetExceeded, match='physical_steps') as failure:
            ep.before_step()
        g.aborted(failure.value)
    summary = ledger.finish('failed')
    ledger.close()
    budget.finish(child_code=1)
    budget.close()
    assert summary['control_step_requests'] <= bound['max_steps']


def test_pending_step_request_is_charged_against_future_step_cap(tmp_path):
    clock = Clock()
    bound = policy(max_steps=1)
    first = session(tmp_path, clock, bound=bound, required=True)
    ledger = InteractionLedger(tmp_path/'interactions', contract={'seed':17}, run_dir=tmp_path/'r1', budget_guard=first.guard)
    saved = ledger.checkpoint_metadata()
    g = ledger.group(logical_attempt=1, logical_episode_start=0, group_size=4)
    g.started()
    ep = g.episode(0)
    ep.before_step()
    g.aborted(RuntimeError('unknown step'))
    ledger.finish('failed')
    ledger.close()
    reference = first.reference()
    first.finish(child_code=1)
    first.close()
    resumed = session(tmp_path, clock, reference=reference, bound=bound, required=True, output='r2')
    current = InteractionLedger(None, contract={'seed':17}, run_dir=tmp_path/'r2', resume=saved, budget_guard=resumed.guard)
    g2 = current.group(logical_attempt=1, logical_episode_start=0, group_size=4)
    g2.started()
    with pytest.raises(BudgetExceeded, match='physical_steps') as failure:
        g2.episode(0).before_step()
    g2.aborted(failure.value)
    current.finish('failed')
    current.close()
    resumed.finish(child_code=1)
    resumed.close()


def test_legacy_unknown_history_cannot_enter_a_budget_as_zero(tmp_path):
    budget = session(tmp_path, Clock(), required=True)
    with pytest.raises(ValueError, match='known durable history'):
        InteractionLedger(tmp_path/'interactions', contract={'seed':17}, run_dir=tmp_path,
            prior_history_unknown=True, budget_guard=budget.guard)
    state = budget.finish(child_code=1)
    budget.close()
    assert state['unknown_consumption'] is True


def test_explicit_budget_cannot_adopt_an_unbudgeted_checkpoint(tmp_path):
    checkpoint = tmp_path/'checkpoint'
    checkpoint.mkdir()
    (checkpoint/'checkpoint.json').write_text('{}')
    reference = tmp_path/'pointer.json'
    reference.write_text(json.dumps({'schema_version':1,'session_id':'fake','session_path':'fake'}))
    with pytest.raises(ValueError, match='untracked'):
        resolve_reference(['train', '--resume', str(checkpoint)], reference)


def job_module():
    path = Path(__file__).resolve().parents[1]/'scripts/cloud_job.py'
    spec = importlib.util.spec_from_file_location('budget_cloud_job', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_supervisor_watchdog_bounds_a_real_cpu_child_and_records_cleanup(tmp_path, monkeypatch):
    module = job_module()
    monkeypatch.setattr(module, 'gpu_sample', lambda: {'available':False})
    config = dict(root=tmp_path/'budgets', rate=0., require_interactions=False,
        limits=policy(max_wall_s=.6, reserve_s=.15))
    code = module.run_job([sys.executable, '-c', 'import time;time.sleep(20)'], tmp_path/'job',
        timeout_hours=1, grace_seconds=.05, budget_config=config)
    assert code == 125
    status = json.loads((tmp_path/'job/status.json').read_text())
    report = json.loads((tmp_path/'job/budget-report.json').read_text())
    assert status['budget_stop_reason'] == 'cumulative_wall_limit'
    assert report['cumulative_wall_s'] > .2 and report['estimated_compute_cny'] == 0
    assert report['provider_bill_verified'] is False and report['provider_poweroff_performed'] is False


def test_supervisor_missing_rate_never_spawns_child(tmp_path, monkeypatch):
    module = job_module()
    marker = tmp_path/'should-not-exist'
    code = module.run_job([sys.executable, '-c', f'from pathlib import Path;Path({str(marker)!r}).touch()'],
        tmp_path/'job', budget_config=dict(root=tmp_path/'budgets', rate=None, limits=limits()))
    assert code == 125 and not marker.exists()


def test_budget_reference_in_marker_and_state_must_match(tmp_path):
    from test_checkpointing import save_case
    from flowvla_rl import checkpointing
    runtime, optimizer, sft, sha, target, progress, extra = save_case(tmp_path)
    marker_path = target/'checkpoint.json'
    marker = json.loads(marker_path.read_text())
    marker['resource_budget'] = dict(session_id='different')
    marker_path.write_text(json.dumps(marker))
    with pytest.raises(ValueError, match='budget reference differs'):
        checkpointing.restore_training_state(optimizer, target, policy=runtime.policy,
            expected_reference_checkpoint=sft, expected_reference_sha256=sha, restore_rng=False)


@pytest.mark.parametrize('flag', ['--resume=', '--res=', '--interaction-session=', '--interaction-sess='])
def test_actual_parser_blocks_unbudgeted_equal_and_abbreviated_resume(tmp_path, flag):
    source = Path(__file__).resolve().parents[1]/'scripts/train_grpo_libero.py'
    sft, old, vlm = tmp_path/'sft', tmp_path/'old', tmp_path/'vlm'
    for path in (sft, old, vlm):
        path.mkdir()
    for path in (sft, old):
        (path/'model.safetensors').write_bytes(b'parser-only invalid weights')
    (old/'checkpoint.json').write_text('{}')
    pointer = tmp_path/'old-session.json'
    pointer.write_text('{}')
    target = pointer if 'interaction' in flag else old
    command = [sys.executable, str(source), '--checkpoint', str(sft), '--reference-checkpoint', str(sft),
        '--vlm-config', str(vlm), flag+str(target)]
    with pytest.raises(ValueError, match='untracked'):
        resolve_reference(command)


def test_admission_and_final_ledger_scans_are_inside_the_metered_window(tmp_path, monkeypatch):
    import resource_budget
    clock = Clock()
    def parsing(command):
        clock.value += 5
        return None
    monkeypatch.setattr(resource_budget, 'command_contract', parsing)
    budget = session(tmp_path, clock)
    assert budget.ticket['started_monotonic'] == 100
    assert budget.guard.remaining()['training_s'] == 85
    Path(budget.ticket['binding_path']).write_text(json.dumps(dict(root='fixture', ledger_id='fixture',
        anchor=dict(seq=1, sha256='fixture'))))
    def scan(*a, **k):
        clock.value += 7
        return {}, dict(unfinished_segments=0, unfinished_groups=0, unfinished_episodes=0,
            last_seq=1, last_sha256='fixture')
    monkeypatch.setattr(resource_budget, 'load_accounting', lambda: type('Reader', (), {'_scan': staticmethod(scan)}))
    state = budget.finish(child_code=0)
    budget.close()
    assert state['segments'][0]['wall_s'] == 12
    assert state['segments'][0]['charged_wall_s'] == 17


def test_end_to_end_cpu_budget_resume_and_export_roundtrip(tmp_path, monkeypatch):
    from test_sampling_group_stop import TinyPolicy
    module = job_module()
    monkeypatch.setattr(module, 'gpu_sample', lambda: {'available':False})
    repo = Path(__file__).resolve().parents[1]
    root = tmp_path/'experiment'
    sft, vlm = tmp_path/'sft', tmp_path/'vlm'
    sft.mkdir()
    vlm.mkdir()
    TinyPolicy().save_pretrained(sft)
    base = [sys.executable, str(repo/'tests/fixtures/budget_training_child.py'),
        str(repo/'scripts/train_grpo_libero.py'), '--checkpoint', str(sft), '--reference-checkpoint', str(sft),
        '--vlm-config', str(vlm), '--sampling-groups', '3', '--max-attempts', '3', '--save-every', '1',
        '--interaction-root', str(root/'interactions')]
    config = dict(root=root/'budgets', rate=0., require_interactions=True,
        limits=policy(max_wall_s=60, reserve_s=1, max_groups=2))
    first_code = module.run_job(base+['--run-root', str(root/'runs/first')], root/'jobs/first',
        grace_seconds=.1, budget_config=config)
    assert first_code == 125
    first_report = json.loads((root/'jobs/first/budget-report.json').read_text())
    checkpoints = list((root/'runs/first').rglob('checkpoint.json'))
    assert len(checkpoints) == 1
    checkpoint = checkpoints[0].parent
    marker = json.loads(checkpoints[0].read_text())
    second_code = module.run_job(base+['--run-root', str(root/'runs/resume'), '--resume='+str(checkpoint)],
        root/'jobs/resume', grace_seconds=.1, budget_config=config)
    assert second_code == 125
    second_report = json.loads((root/'jobs/resume/budget-report.json').read_text())
    assert first_report['resource_budget']['session_id'] == second_report['resource_budget']['session_id']
    assert marker['resource_budget']['session_id'] == first_report['resource_budget']['session_id']
    assert second_report['cumulative_wall_s'] > first_report['cumulative_wall_s']
    summaries = list((root/'runs/resume').rglob('interaction-summary.json'))
    physical = json.loads(summaries[0].read_text())
    assert physical['groups_started'] == 2 and physical['episodes_started'] == 8 and physical['control_step_requests'] == 8
    export_path = repo/'scripts/export_cloud_return.py'
    spec = importlib.util.spec_from_file_location('budget_export_roundtrip', export_path)
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    manifest = exporter.export_evidence(root, tmp_path/'return')
    accounting = set(manifest['referenced_accounting_files'])
    assert any(p.startswith('budgets/') for p in accounting) and any(p.startswith('interactions/') for p in accounting)
    for filename in ('small.tar.gz','checkpoints.tar.gz'):
        with tarfile.open(tmp_path/'return'/filename) as archive:
            for member in archive.getmembers():
                assert hashlib.sha256(archive.extractfile(member).read()).hexdigest() == manifest['files'][member.name]['sha256']
    (tmp_path/'budget-example.json').write_text(json.dumps(dict(first=first_report, resumed=second_report,
        physical=physical, referenced_files=manifest['referenced_accounting_files']), indent=2))


def test_external_watchdog_stops_group_after_supervisor_sigkill(tmp_path):
    import psutil
    repo = Path(__file__).resolve().parents[1]
    child_pid = tmp_path/'child.pid'
    worker_pid = tmp_path/'worker.pid'
    child = ("import subprocess,sys,time,signal;from pathlib import Path;"
        "signal.signal(signal.SIGINT,signal.SIG_IGN);signal.signal(signal.SIGTERM,signal.SIG_IGN);"
        f"Path({str(child_pid)!r}).write_text(str(__import__('os').getpid()));"
        "w=subprocess.Popen([sys.executable,'-c',\"import signal,time;signal.signal(signal.SIGINT,signal.SIG_IGN);signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(20)\"]);"
        f"Path({str(worker_pid)!r}).write_text(str(w.pid));time.sleep(20)")
    parent_code = ("import cloud_job;from pathlib import Path;cloud_job.gpu_sample=lambda:{'available':False};"
        f"cloud_job.run_job([{sys.executable!r},'-c',{child!r}],Path({str(tmp_path/'job')!r}),"
        f"grace_seconds=.05,budget_config={{'root':Path({str(tmp_path/'budgets')!r}),'rate':0.,"
        f"'limits':{policy(max_wall_s=30, reserve_s=.2)!r}}})")
    process = subprocess.Popen([sys.executable, '-c', parent_code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic()+8
        while not worker_pid.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert worker_pid.exists()
        os.kill(process.pid, signal.SIGKILL)
        process.wait(timeout=3)
        for path in (child_pid, worker_pid):
            pid = int(path.read_text())
            deadline = time.monotonic()+5
            while psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE and time.monotonic() < deadline:
                time.sleep(.02)
            assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
        deadline = time.monotonic()+2
        while not (tmp_path/'job/budget-stop.json').exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert json.loads((tmp_path/'job/budget-stop.json').read_text())['reason'] == 'supervisor_lost'
        reference = json.loads((tmp_path/'job/budget-session.json').read_text())
        assert load_state(reference['session_path'])['active'] is not None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        for path in (child_pid, worker_pid):
            if path.exists():
                try:
                    os.kill(int(path.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass


def test_unsealed_settlement_cannot_be_used_as_a_completed_budget(tmp_path):
    clock = Clock()
    first = session(tmp_path, clock)
    reference = first.reference()
    clock.value += 10
    first.finish(child_code=0, defer_seal=True)
    first.close()  # parent loss after state commit, before output/settlement receipt
    with pytest.raises(ValueError, match='Unsealed budget'):
        session(tmp_path, clock, reference=reference, output='resume')


def test_receipt_includes_final_output_window_and_reserve_is_separate(tmp_path):
    from resource_budget import budget_summary
    clock = Clock()
    budget = session(tmp_path, clock)
    clock.value += 10
    budget.finish(child_code=0, defer_seal=True)
    clock.value += 2  # e.g. writing job report/status after the state commit
    budget.finalize()
    budget.close()
    report = budget_summary(budget.path)
    assert report['measured_closed_wall_s'] == 12
    assert report['charged_wall_s'] == 15
    assert report['consumption_complete']


def test_settlement_beyond_reserved_window_blocks_further_runs(tmp_path):
    clock = Clock()
    budget = session(tmp_path, clock)
    reference = budget.reference()
    clock.value += 10
    budget.finish(child_code=0, defer_seal=True)
    clock.value += 6
    with pytest.raises(BudgetExceeded, match='settlement'):
        budget.finalize()
    budget.close()
    with pytest.raises(ValueError, match='unfinished/unknown'):
        session(tmp_path, clock, reference=reference, output='next')


def test_budget_watchdog_termination_does_not_depend_on_stop_log_write(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1]/'scripts/budget_watchdog.py'
    spec = importlib.util.spec_from_file_location('budget_watchdog_io', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    read, write = os.pipe()
    os.close(write)
    stopped = []
    monkeypatch.setattr(module, 'stop', lambda pgid, grace: stopped.append(pgid))
    def fail_after_ready(path, value):
        if str(path).endswith('stop.json'):
            raise OSError('injected full disk')
    monkeypatch.setattr(module, 'durable_json', fail_after_ready)
    monkeypatch.setattr(sys, 'argv', ['watchdog', '--parent-fd',str(read),'--pgid','123456',
        '--deadline',str(time.monotonic()+10),'--reason','wall','--grace','.01',
        '--stop-file',str(tmp_path/'stop.json'),'--ready-file',str(tmp_path/'ready.json')])
    try:
        with pytest.raises(OSError, match='full disk'):
            module.main()
    finally:
        os.close(read)
    assert stopped == [123456]


def test_unclean_interaction_segment_is_not_admitted_as_a_complete_prefix(tmp_path):
    clock = Clock()
    budget = session(tmp_path, clock, required=True)
    ledger = InteractionLedger(tmp_path/'interactions', contract={'seed':17}, run_dir=tmp_path/'r', budget_guard=budget.guard)
    group(ledger, 1)
    ledger.close()  # missing normal segment-end, even though rows themselves parse
    reference = budget.reference()
    budget.finish(child_code=1)
    budget.close()
    with pytest.raises(ValueError, match='unfinished/unknown'):
        session(tmp_path, clock, reference=reference, required=True, output='next')
