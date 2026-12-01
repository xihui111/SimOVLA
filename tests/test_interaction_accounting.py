"""Durable physical counts with fake environments/tiny CPU training; no VLA/CUDA."""
import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_model

from flowvla_rl import checkpointing, libero_rollout
from flowvla_rl.interaction_accounting import InteractionLedger, summarize_interactions
from test_libero_rollout import libero_stack, _make_runtime, MAX_STEPS
from test_sampling_group_stop import TinyPolicy, Processor


def opened(tmp_path, **kwargs):
    return InteractionLedger(tmp_path/'interactions', contract={'seed': 17}, run_dir=tmp_path/'run', **kwargs)


def full_group(ledger, attempt, *, size=2, steps=2):
    group = ledger.group(logical_attempt=attempt, logical_episode_start=(attempt-1)*size, group_size=size)
    group.started()
    for i in range(size):
        ep = group.episode(i)
        for _ in range(steps):
            ep.before_step()
            ep.after_step()
        ep.completed(steps)
    group.collected()
    group.accepted()
    return group


def test_resume_preserves_discarded_tail_and_repeated_logical_ids(tmp_path):
    first = opened(tmp_path)
    full_group(first, 1)
    saved = first.checkpoint_metadata()
    full_group(first, 2)
    first.finish('failed')
    first.close()
    resumed = opened(tmp_path, resume=saved)
    full_group(resumed, 2)
    result = resumed.finish('target_reached')
    resumed.close()
    assert result['groups_started'] == result['groups_collected'] == result['groups_accepted'] == 3
    assert result['episodes_started'] == result['episodes_completed'] == 6
    assert result['distinct_logical_episode_ids'] == 4
    assert result['control_steps_confirmed'] == 12 and result['coverage_complete']
    assert len(result['segments']) == 2


def test_unclean_segment_and_inflight_step_remain_unknown_after_resume(tmp_path):
    first = opened(tmp_path)
    saved = first.checkpoint_metadata()
    group = first.group(logical_attempt=1, logical_episode_start=0, group_size=2)
    group.started()
    ep = group.episode(0)
    ep.before_step()
    ep.after_step()
    ep.before_step()
    first.close()  # process-loss analogue: no abort/segment-end callback
    resumed = opened(tmp_path, resume=saved)
    full_group(resumed, 1)
    result = resumed.finish('target_reached')
    resumed.close()
    assert result['control_steps_confirmed'] == 5
    assert result['unconfirmed_step_requests'] == 1
    assert result['unfinished_segments'] == result['unfinished_episodes'] == 1
    assert not result['coverage_complete']


def test_missing_rolled_back_or_changed_root_cannot_start_zero_counts(tmp_path):
    ledger = opened(tmp_path)
    saved = ledger.checkpoint_metadata()
    full_group(ledger, 1)
    later = ledger.checkpoint_metadata()
    ledger.finish('failed')
    ledger.close()
    with pytest.raises(ValueError, match='cannot silently change'):
        InteractionLedger(tmp_path/'different', contract={'seed': 17}, run_dir=tmp_path, resume=saved)
    original = Path(saved['root'])/(saved['ledger_id']+'.jsonl')
    raw = original.read_bytes()
    original.write_bytes(b'\n'.join(raw.splitlines()[:saved['anchor']['seq']])+b'\n')
    with pytest.raises(ValueError, match='missing header/checkpoint prefix'):
        opened(tmp_path, resume=later)
    original.unlink()
    with pytest.raises(FileNotFoundError):
        opened(tmp_path, resume=saved)


def test_single_writer_lock_and_duplicate_episode_rejection(tmp_path):
    ledger = opened(tmp_path)
    saved = ledger.checkpoint_metadata()
    with pytest.raises(BlockingIOError):
        opened(tmp_path, resume=saved)
    group = ledger.group(logical_attempt=1, logical_episode_start=0, group_size=2)
    group.started()
    ep = group.episode(0)
    ep.completed(0)
    with pytest.raises(ValueError, match='identity'):
        group.episode(0)
    group.aborted(RuntimeError())
    ledger.finish('failed')
    ledger.close()


@pytest.mark.parametrize('metadata', [{}, [], {'schema_version': 1, 'ledger_id': '../invalid'}])
def test_invalid_saved_identity_cannot_be_treated_as_fresh_tracking(tmp_path, metadata):
    with pytest.raises(ValueError, match='Invalid saved interaction identity'):
        opened(tmp_path, resume=metadata)
    assert not (tmp_path/'interactions').exists()


def test_uncollected_or_duplicate_group_acceptance_cannot_write_bad_events(tmp_path):
    ledger = opened(tmp_path)
    group = ledger.group(logical_attempt=1, logical_episode_start=0, group_size=2)
    group.started()
    with pytest.raises(ValueError, match='incomplete'):
        group.accepted()
    for i in range(2):
        group.episode(i).completed(0)
    group.collected()
    group.accepted()
    with pytest.raises(ValueError, match='incomplete'):
        group.accepted()
    report = ledger.finish('target_reached')
    ledger.close()
    assert report['groups_accepted'] == 1 and report['coverage_complete']


def test_truncating_newer_complete_segments_is_detected_beyond_old_checkpoint(tmp_path):
    first = opened(tmp_path)
    full_group(first, 1)
    saved = first.checkpoint_metadata()
    first.finish('failed')
    first.close()
    path = Path(saved['root'])/(saved['ledger_id']+'.jsonl')
    first_segment = path.read_bytes()
    second = opened(tmp_path, resume=saved)
    full_group(second, 2)
    second.finish('failed')
    second.close()
    path.write_bytes(first_segment)  # Old checkpoint anchor still exists.
    report = summarize_interactions(path)
    assert report['groups_started'] == 1 and not report['coverage_complete']
    assert report['integrity_error'] == 'Interaction journal missing high-water prefix'
    with pytest.raises(ValueError, match='high-water prefix'):
        opened(tmp_path, resume=saved)


@pytest.mark.parametrize('damage', ['truncated', 'duplicate'])
def test_invalid_journal_reports_prefix_lower_bound_and_refuses_append(tmp_path, damage):
    ledger = opened(tmp_path)
    full_group(ledger, 1)
    saved = ledger.checkpoint_metadata()
    ledger.finish('target_reached')
    ledger.close()
    path = Path(saved['root'])/(saved['ledger_id']+'.jsonl')
    with path.open('ab') as stream:
        stream.write(b'{"incomplete":' if damage == 'truncated' else path.read_bytes().splitlines()[-1]+b'\n')
    report = summarize_interactions(path)
    assert report['control_steps_confirmed'] == 4 and report['integrity_error']
    assert not report['coverage_complete']
    with pytest.raises(ValueError, match='Invalid interaction journal'):
        opened(tmp_path, resume=saved)


@pytest.mark.parametrize('damage', ['missing', 'invalid_type', 'wrong_hash'])
def test_missing_or_damaged_high_water_is_not_coverage_complete(tmp_path, damage):
    ledger = opened(tmp_path)
    full_group(ledger, 1)
    saved = ledger.checkpoint_metadata()
    ledger.finish('target_reached')
    ledger.close()
    path = Path(saved['root'])/(saved['ledger_id']+'.jsonl')
    head = Path(str(path)+'.head.json')
    if damage == 'missing':
        head.unlink()
    elif damage == 'invalid_type':
        head.write_text('[]')
    else:
        data = json.loads(head.read_text())
        data['sha256'] = '0'*64
        head.write_text(json.dumps(data))
    report = summarize_interactions(path)
    assert not report['coverage_complete'] and report['integrity_error']
    with pytest.raises(ValueError):
        opened(tmp_path, resume=saved)


def test_read_only_cli_works_with_isolated_system_python_without_torch(tmp_path):
    ledger = opened(tmp_path)
    full_group(ledger, 1)
    ledger.finish('target_reached')
    ledger.close()
    script = Path(__file__).resolve().parents[1]/'scripts/summarize_interactions.py'
    result = subprocess.run(['/usr/bin/python3', '-I', str(script), str(ledger.path)],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)['control_steps_confirmed'] == 4


def test_segment_end_does_not_hide_an_open_group(tmp_path):
    ledger = opened(tmp_path)
    ledger.group(logical_attempt=1, logical_episode_start=0, group_size=2).started()
    report = ledger.finish('failed')
    ledger.close()
    assert report['unfinished_groups'] == 1 and not report['coverage_complete']


def test_head_update_failure_retry_never_appends_a_duplicate_segment_end(tmp_path, monkeypatch):
    ledger = opened(tmp_path)
    full_group(ledger, 1)
    advance = ledger._advance_head
    calls = []
    def failed_once():
        calls.append(True)
        if len(calls) == 1:
            raise OSError('injected head update failure')
        return advance()
    monkeypatch.setattr(ledger, '_advance_head', failed_once)
    with pytest.raises(OSError):
        ledger.finish('target_reached')
    report = ledger.finish('failed')
    ledger.close()
    assert report['coverage_complete'] and report['high_water_verified']
    events = [json.loads(line) for line in ledger.path.read_text().splitlines()]
    assert sum(e['kind'] == 'segment_end' for e in events) == 1


def test_failed_request_write_prevents_the_environment_step(tmp_path, libero_stack, monkeypatch):
    runtime = _make_runtime()
    ledger = opened(tmp_path)
    write = ledger._write
    def failed_write(kind, **fields):
        if kind == 'step_request':
            raise OSError('injected accounting write failure')
        return write(kind, **fields)
    monkeypatch.setattr(ledger, '_write', failed_write)
    group = ledger.group(logical_attempt=1, logical_episode_start=0, group_size=2)
    with pytest.raises(OSError) as failure:
        libero_rollout.collect_group(runtime, group_size=2, eta=.4, init_state_id=0,
            reset_seed=1, policy_seed=17, interaction_observer=group)
    group.aborted(failure.value)
    report = ledger.finish('failed')
    ledger.close()
    assert runtime.env.total_steps == report['control_steps_confirmed'] == report['control_step_requests'] == 0


def test_actual_collectors_count_only_policy_steps_and_leave_rng_unchanged(tmp_path, libero_stack):
    plain_runtime = _make_runtime(success_at=(None, 3, None))
    kwargs = dict(group_size=3, eta=.4, init_state_id=2, reset_seed=5, policy_seed=17)
    plain, _ = libero_rollout.collect_group(plain_runtime, **kwargs)
    rng = torch.get_rng_state().clone()
    runtime = _make_runtime(success_at=(None, 3, None))
    ledger = opened(tmp_path)
    group = ledger.group(logical_attempt=1, logical_episode_start=0, group_size=3)
    counted, _ = libero_rollout.collect_group(runtime, interaction_observer=group, **kwargs)
    group.accepted()
    result = ledger.finish('target_reached')
    ledger.close()
    assert result['control_steps_confirmed'] == sum(e.steps for e in counted) == 2*MAX_STEPS+3
    assert result['control_step_requests'] == result['control_steps_confirmed']
    assert result['groups_collected'] == 1 and result['episodes_completed'] == 3
    assert runtime.env.total_steps == result['control_steps_confirmed']
    assert torch.equal(torch.get_rng_state(), rng)
    assert [e.steps for e in counted] == [e.steps for e in plain]
    assert [e.initial_observation_digest for e in counted] == [e.initial_observation_digest for e in plain]
    for a, b in zip(counted, plain):
        for x, y in zip(a.chunks, b.chunks):
            assert torch.equal(x.trajectory.actions, y.trajectory.actions)


def test_all_collected_episodes_count_even_when_group_identity_fails(tmp_path, libero_stack, monkeypatch):
    runtime = _make_runtime()
    ledger = opened(tmp_path)
    group = ledger.group(logical_attempt=1, logical_episode_start=0, group_size=2)
    def rejected(episodes):
        raise AssertionError('injected group identity mismatch')
    monkeypatch.setattr(libero_rollout, 'assert_group_identity', rejected)
    with pytest.raises(AssertionError) as failure:
        libero_rollout.collect_group(runtime, group_size=2, eta=.4, init_state_id=0,
            reset_seed=1, policy_seed=17, interaction_observer=group)
    group.aborted(failure.value)
    result = ledger.finish('failed')
    ledger.close()
    assert result['groups_collected'] == 1 and result['groups_accepted'] == 0
    assert result['episodes_completed'] == 2 and result['control_steps_confirmed'] == 2*MAX_STEPS


def test_env_step_exception_has_one_unconfirmed_request(tmp_path, libero_stack, monkeypatch):
    runtime = _make_runtime()
    original = runtime.env.step
    def failing(action):
        output = original(action)
        if runtime.env.total_steps == 2:
            raise RuntimeError('injected after physical advancement')
        return output
    monkeypatch.setattr(runtime.env, 'step', failing)
    ledger = opened(tmp_path)
    group = ledger.group(logical_attempt=1, logical_episode_start=0, group_size=2)
    with pytest.raises(RuntimeError) as failure:
        libero_rollout.collect_group(runtime, group_size=2, eta=.4, init_state_id=0,
            reset_seed=1, policy_seed=17, interaction_observer=group)
    group.aborted(failure.value)
    result = ledger.finish('failed')
    ledger.close()
    assert runtime.env.total_steps == 2
    assert result['control_steps_confirmed'] == 1 and result['unconfirmed_step_requests'] == 1
    assert result['episodes_completed'] == 0 and result['episodes_aborted'] == 1
    assert not result['coverage_complete']


@pytest.fixture
def cli_rig(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1]/'scripts/train_grpo_libero.py'
    sft, vlm = tmp_path/'sft', tmp_path/'vlm'
    sft.mkdir()
    vlm.mkdir()
    TinyPolicy().save_pretrained(sft)
    runs = []
    def run(*, tracked=True, resume=None, fail=False, fault_attempt=3, session=None):
        spec = importlib.util.spec_from_file_location(f'accounting_cli_{len(runs)}', source)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        argv = ['--checkpoint', str(sft), '--reference-checkpoint', str(sft), '--vlm-config', str(vlm),
            '--sampling-groups', '4', '--max-attempts', '4', '--save-every', '1', '--seed', '17']
        if tracked:
            argv += ['--interaction-root', str(tmp_path/'physical')]
        if resume:
            argv += ['--resume', str(resume)]
        if session:
            argv += ['--interaction-session', str(session)]
        args = cli.parse_args(argv)
        item = dict(saves=[], statuses=[])
        runs.append(item)
        monkeypatch.setattr(cli, 'parse_args', lambda: args)
        def runtime_factory(current, *a, **k):
            policy = TinyPolicy()
            if resume:
                load_model(policy, str(Path(current)/'model.safetensors'))
            return SimpleNamespace(policy=policy, preprocessor=Processor('pre'), postprocessor=Processor('post'),
                select_task=lambda task: None, close=lambda: None)
        monkeypatch.setattr(cli, 'make_runtime', runtime_factory)
        monkeypatch.setattr(cli, 'fixed_reference_from_sft', lambda *a, **k: TinyPolicy().requires_grad_(False))
        def collect(runtime, **kwargs):
            attempt = kwargs['episode_id_start']//4+1
            observer = kwargs.get('interaction_observer')
            if observer:
                observer.started()
            episodes = []
            for i in range(4):
                ep = observer.episode(i) if observer else None
                for step in range(3):
                    if ep:
                        ep.before_step()
                    if fail and attempt == fault_attempt and i == 1 and step == 1:
                        raise RuntimeError('injected interrupted step')
                    if ep:
                        ep.after_step()
                episodes.append(SimpleNamespace(success=attempt in (1, 3) and i == 0, steps=3, chunks=[]))
                if ep:
                    ep.completed(3)
            if observer:
                observer.collected()
            return episodes, [object()]
        monkeypatch.setattr(cli, 'collect_group', collect)
        def optimize(policy, reference, chunks, optimizer, **kwargs):
            loss = policy.weight.square().sum()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            return dict(loss=float(loss.detach()), pg_loss=0., kl=0., ratio_mean=1., clip_fraction=0., grad_norm=.5, optimizer_steps=1., chunks=1.)
        monkeypatch.setattr(cli, 'optimize_grpo', optimize)
        def save(runtime, optimizer, directory, **kwargs):
            saved = checkpointing.save_training_checkpoint(runtime, optimizer, directory,
                reference_sha256=checkpointing.file_sha256(sft/'model.safetensors'), **kwargs)
            item['saves'].append(Path(directory))
            return saved
        monkeypatch.setattr(cli, 'save_training_checkpoint', save)
        def restore(optimizer, directory, **kwargs):
            return checkpointing.restore_training_state(optimizer, directory,
                expected_reference_sha256=checkpointing.file_sha256(sft/'model.safetensors'), **kwargs)
        monkeypatch.setattr(cli, 'restore_training_state', restore)
        class Ledger:
            def __init__(self, *a, **k):
                self.path = tmp_path/f'run-{len(runs)}'
                self.path.mkdir()
                item['path'] = self.path
            def log_metrics(self, row):
                pass
            def set_status(self, status, **kwargs):
                item['statuses'].append(status)
        monkeypatch.setattr(cli, 'RunLedger', Ledger)
        monkeypatch.setattr(cli, 'resource_summary', lambda: {})
        cli.main()
        item['summary'] = json.loads((item['path']/'summary.json').read_text())
        return item
    return SimpleNamespace(run=run, runs=runs)


def test_cli_checkpoint_anchor_resumes_full_physical_history_automatically(cli_rig):
    with pytest.raises(RuntimeError, match='interrupted step'):
        cli_rig.run(fail=True)
    failed = cli_rig.runs[-1]
    checkpoint = failed['saves'][-1]
    # Omit the root: the checkpoint must re-open the same append-only journal.
    resumed = cli_rig.run(tracked=False, resume=checkpoint)
    summary = resumed['summary']
    physical = summary['interaction_accounting']
    assert summary['attempted_groups'] == 4 and summary['episodes'] == 16 and summary['completed_updates'] == 2
    assert physical['groups_started'] == 6 and physical['groups_collected'] == physical['groups_accepted'] == 5
    assert physical['episodes_started'] == 22 and physical['episodes_completed'] == 21
    assert physical['distinct_logical_episode_ids'] == 16
    assert physical['control_steps_confirmed'] == 64 and physical['unconfirmed_step_requests'] == 1
    assert not physical['coverage_complete'] and len(physical['segments']) == 2
    (failed['path'].parent/'accounting-example.json').write_text(json.dumps(summary, indent=2))


def test_untracked_legacy_tail_is_unknown_instead_of_zero(cli_rig):
    with pytest.raises(RuntimeError):
        cli_rig.run(tracked=False, fail=True)
    checkpoint = cli_rig.runs[-1]['saves'][-1]
    resumed = cli_rig.run(resume=checkpoint)
    physical = resumed['summary']['interaction_accounting']
    assert physical['prior_history_unknown'] and not physical['coverage_complete']
    assert physical['groups_started'] == 3 and physical['episodes_completed'] == 12
    assert physical['control_steps_confirmed'] == 36


def test_sft_restart_without_any_checkpoint_keeps_prior_physical_counts(cli_rig):
    with pytest.raises(RuntimeError):
        cli_rig.run(fail=True, fault_attempt=1)
    failed = cli_rig.runs[-1]
    assert failed['saves'] == []
    restarted = cli_rig.run(tracked=False, session=failed['path']/'interaction-session.json')
    physical = restarted['summary']['interaction_accounting']
    assert restarted['summary']['attempted_groups'] == 4 and restarted['summary']['episodes'] == 16
    assert physical['groups_started'] == 5 and physical['groups_collected'] == 4
    assert physical['episodes_started'] == 18 and physical['episodes_completed'] == 17
    assert physical['control_steps_confirmed'] == 52 and physical['unconfirmed_step_requests'] == 1
    assert len(physical['segments']) == 2


@pytest.mark.parametrize('metadata', [None, {}, []])
def test_invalid_session_file_does_not_create_fresh_zero_count_ledger(cli_rig, tmp_path, metadata):
    path = tmp_path/'invalid-session.json'
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='session metadata'):
        cli_rig.run(session=path)
    assert not (tmp_path/'physical').exists()


def test_session_pointer_must_be_published_before_sampling(cli_rig, monkeypatch):
    from flowvla_rl import interaction_accounting
    publish = interaction_accounting._durable_json
    def failed_pointer(path, value):
        if Path(path).name == 'interaction-session.json':
            raise OSError('injected session pointer failure')
        return publish(path, value)
    monkeypatch.setattr(interaction_accounting, '_durable_json', failed_pointer)
    with pytest.raises(OSError, match='session pointer'):
        cli_rig.run()
    failed = cli_rig.runs[-1]
    report = json.loads((failed['path']/'interaction-summary.json').read_text())
    assert report['groups_started'] == report['episodes_started'] == report['control_steps_confirmed'] == 0
    assert failed['saves'] == [] and failed['statuses'][-1] == 'failed'
