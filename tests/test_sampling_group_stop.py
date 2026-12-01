"""Run the real CLI controller/checkpointer with tiny CPU policies and fake rollouts.

No SmolVLA, LIBERO, renderer, real checkpoint or CUDA is constructed. The toy
optimizer really steps and full toy model/AdamW/RNG/progress files are written.
"""
import copy
import importlib.util
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.torch import load_model, save_model
import torch

from flowvla_rl import checkpointing


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.25]))
        self.frozen = torch.nn.Parameter(torch.tensor([0.75]), requires_grad=False)

    def save_pretrained(self, directory):
        directory = Path(directory)
        save_model(self, str(directory/'model.safetensors'))
        (directory/'config.json').write_text('{"fixture":true}')


class Processor:
    def __init__(self, name):
        self.name = name

    def save_pretrained(self, directory):
        (Path(directory)/f'{self.name}.json').write_text('{"fixture":true}')


@pytest.fixture
def rig(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1]/'scripts/train_grpo_libero.py'
    spec = importlib.util.spec_from_file_location('sampling_stop_cli_test', source)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    parse_args = cli.parse_args
    sft, vlm = tmp_path/'sft', tmp_path/'vlm'
    sft.mkdir()
    vlm.mkdir()
    TinyPolicy().save_pretrained(sft)
    reference_sha = checkpointing.file_sha256(sft/'model.safetensors')
    manifest = tmp_path/'states.json'
    manifest.write_text(json.dumps(dict(schema_version=1, suite='libero_object', task_id=0,
        pool_size=50, pilot=[0, 1, 2], train=list(range(3, 30)),
        monitor=list(range(30, 40)), test=list(range(40, 50)))))
    base = ['--checkpoint', str(sft), '--reference-checkpoint', str(sft),
            '--vlm-config', str(vlm), '--init-state-manifest', str(manifest), '--seed', '17']
    records = []

    def run(pattern, flags, *, partial=False, save_failure=False, interrupt_after=None):
        args = parse_args(base+flags)
        current = dict(args=args, calls=[], saves=[], statuses=[], metrics=[], closed=False)
        records.append(current)
        monkeypatch.setattr(cli, 'parse_args', lambda: args)
        def runtime_factory(checkpoint, *a, **k):
            policy = TinyPolicy()
            if args.resume:
                load_model(policy, str(Path(checkpoint)/'model.safetensors'))
            current['policy'] = policy
            def close():
                current['closed'] = True
            return SimpleNamespace(policy=policy, preprocessor=Processor('pre'),
                postprocessor=Processor('post'), select_task=lambda task: None, close=close)
        monkeypatch.setattr(cli, 'make_runtime', runtime_factory)
        monkeypatch.setattr(cli, 'fixed_reference_from_sft',
                            lambda *a, **k: TinyPolicy().requires_grad_(False))
        def collect(runtime, **kwargs):
            if interrupt_after is not None and len(current['calls']) == interrupt_after:
                raise RuntimeError('fixture interrupted before next group')
            index = kwargs['episode_id_start']//args.group_size
            reward = dict(M=[True, False, False, False], F=[False]*4, S=[True]*4)[pattern[index]]
            draws = (random.random(), float(np.random.random()), float(torch.rand(1).item()))
            current['calls'].append(dict(index=index, draws=draws, **kwargs))
            episodes = [SimpleNamespace(success=x, steps=1, chunks=[]) for x in reward]
            if partial:
                episodes.pop()
            return episodes, [object()]
        monkeypatch.setattr(cli, 'collect_group', collect)
        def optimize(policy, reference, chunks, optimizer, **kwargs):
            loss = policy.weight.square().sum()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            return dict(loss=float(loss.detach()), pg_loss=0., kl=0., ratio_mean=1.,
                clip_fraction=0., grad_norm=0.5, optimizer_steps=1., chunks=1.)
        monkeypatch.setattr(cli, 'optimize_grpo', optimize)
        def save(runtime, optimizer, target, **kwargs):
            if save_failure:
                raise RuntimeError('fixture final save failed')
            current['saves'].append(Path(target))
            current['rng_before_last_save'] = dict(python=random.getstate(), numpy=np.random.get_state(),
                                                  torch_cpu=torch.get_rng_state().clone())
            return checkpointing.save_training_checkpoint(runtime, optimizer, target,
                reference_sha256=reference_sha, **kwargs)
        monkeypatch.setattr(cli, 'save_training_checkpoint', save)
        def restore(optimizer, directory, **kwargs):
            return checkpointing.restore_training_state(optimizer, directory,
                expected_reference_sha256=reference_sha, **kwargs)
        monkeypatch.setattr(cli, 'restore_training_state', restore)
        class Ledger:
            def __init__(self, *a, **k):
                self.path = tmp_path/f'run-{len(records)}'
                self.path.mkdir()
                current['path'] = self.path
            def log_metrics(self, row):
                current['metrics'].append(row)
            def set_status(self, status, **kwargs):
                current['statuses'].append(status)
        monkeypatch.setattr(cli, 'RunLedger', Ledger)
        monkeypatch.setattr(cli, 'resource_summary', lambda: dict(fixture_cpu_only=True))
        cli.main()
        current['summary'] = json.loads((current['path']/'summary.json').read_text())
        return current

    return SimpleNamespace(cli=cli, parse=parse_args, base=base, run=run, records=records)


def read_final(result):
    directory = Path(result['summary']['final_checkpoint'])
    marker = json.loads((directory/'checkpoint.json').read_text())
    for name, item in marker['files'].items():
        assert (directory/name).stat().st_size == item['bytes']
        assert checkpointing.file_sha256(directory/name) == item['sha256']
    state = torch.load(directory/'training_state.pt', map_location='cpu', weights_only=False)
    assert marker['boundary'] == state['boundary'] == 'after_complete_group_empty_pending_next_explicit_group_reset'
    assert state['extra']['resume_boundary'] == 'after_complete_group_with_empty_pending'
    assert state['extra']['pending_groups'] == 0 and state['simulator_state_saved'] is False
    assert state['rng']['python'] == result['rng_before_last_save']['python']
    assert torch.equal(state['rng']['torch_cpu'], result['rng_before_last_save']['torch_cpu'])
    np.testing.assert_equal(state['rng']['numpy'], result['rng_before_last_save']['numpy'])
    assert result['closed'] and result['statuses'][-1] == 'complete'
    return directory, state


def test_collapsed_tail_counts_and_saves_new_full_progress_and_rng(rig):
    result = rig.run('MFMF', ['--sampling-groups', '4', '--max-attempts', '4', '--save-every', '1'])
    directory, state = read_final(result)
    assert len(result['calls']) == 4 and len(result['saves']) == 3
    assert directory.parent.name == 'group_0004_update_0002'
    assert result['saves'][-2].parent.name == 'group_0003_update_0002'
    assert state['progress'] == dict(attempted_groups=4, completed_updates=2, episodes=16,
        collapsed_groups=2, collapse_window=[0, 1, 0, 1])
    previous = torch.load(result['saves'][-2]/'training_state.pt', weights_only=False)
    assert previous['progress']['attempted_groups'] == 3
    assert not torch.equal(previous['rng']['torch_cpu'], state['rng']['torch_cpu'])
    assert result['summary']['termination_reason'] == 'sampling_group_target_reached'
    assert result['summary']['target_completed_updates'] is None


@pytest.mark.parametrize('pattern,save_every,updates,saves', [
    ('FFF', 1, 0, 1), ('MSM', 1, 2, 2), ('MFF', 10, 1, 1), ('MMM', 10, 3, 1),
])
def test_final_save_includes_zero_updates_off_period_and_exact_period(rig, pattern, save_every, updates, saves):
    result = rig.run(pattern, ['--sampling-groups', '3', '--max-attempts', '3',
                               '--save-every', str(save_every)])
    _, state = read_final(result)
    assert state['progress']['attempted_groups'] == 3 and state['progress']['episodes'] == 12
    assert state['progress']['completed_updates'] == updates and len(result['saves']) == saves
    if updates == 0:
        assert state['optimizer']['state'] == {}
        audit = json.loads((result['path']/'audit-final.json').read_text())
        assert audit['trainable_changed_since_start'] is False
    else:
        assert [float(x['step']) for x in state['optimizer']['state'].values()] == [float(updates)]


def test_fixed_group_resume_continues_total_groups_with_real_toy_optimizer_state(rig):
    flags = ['--sampling-groups', '5', '--max-attempts', '5', '--save-every', '1']
    with pytest.raises(RuntimeError, match='fixture interrupted'):
        rig.run('MFMFM', flags, interrupt_after=3)
    first = rig.records[-1]
    checkpoint = first['saves'][-1]
    assert first['statuses'][-1] == 'failed' and first['closed']
    # Same declared total five before/after interruption, not five more.
    second = rig.run('MFMFM', flags+['--resume', str(checkpoint)])
    _, state = read_final(second)
    assert [row['index'] for row in second['calls']] == [3, 4]
    assert second['calls'][0]['episode_id_start'] == 12
    assert second['calls'][0]['reset_seed'] == 20
    assert state['progress'] == dict(attempted_groups=5, completed_updates=3, episodes=20,
        collapsed_groups=2, collapse_window=[0, 1, 0, 1, 0])


@pytest.mark.parametrize('flags', [
    ['--sampling-groups', '0'], ['--sampling-groups', '-1'],
    ['--sampling-groups', '2', '--groups', '2'],
    ['--sampling-groups', '2', '--groups-per-update', '2'],
    ['--sampling-groups', '4'], ['--sampling-groups', '4', '--max-attempts', '3'],
])
def test_invalid_or_ambiguous_targets_fail_before_runtime(rig, flags):
    with pytest.raises(SystemExit):
        rig.parse(rig.base+flags)


def test_automatic_cap_can_cover_fixed_group_target(rig):
    result = rig.run('MFFF', ['--sampling-groups', '4', '--max-attempts', '0'])
    _, state = read_final(result)
    assert state['progress']['attempted_groups'] == 4


def test_partial_group_is_not_counted_or_reported_complete(rig):
    with pytest.raises(RuntimeError, match='Incomplete sampling group'):
        rig.run('M', ['--sampling-groups', '1'], partial=True)
    result = rig.records[-1]
    assert result['saves'] == [] and result['metrics'] == []
    assert not (result['path']/'summary.json').exists()
    assert not (result['path']/'groups.jsonl').exists()
    assert result['statuses'][-1] == 'failed' and result['closed']


def test_collapse_guard_still_aborts_before_fixed_target(rig):
    with pytest.raises(RuntimeError, match='collapse-rate limit'):
        rig.run('FFF', ['--sampling-groups', '3', '--collapse-window', '2'])
    result = rig.records[-1]
    assert len(result['calls']) == 2 and result['saves'] == []
    assert result['statuses'][-1] == 'failed' and not (result['path']/'summary.json').exists()


def test_failed_final_save_cannot_publish_complete_summary(rig):
    with pytest.raises(RuntimeError, match='fixture final save failed'):
        rig.run('F', ['--sampling-groups', '1'], save_failure=True)
    result = rig.records[-1]
    assert result['statuses'][-1] == 'failed' and result['closed']
    assert not (result['path']/'summary.json').exists()


def test_legacy_update_target_still_stops_on_updates_with_original_boundary(rig):
    result = rig.run('MFMS', ['--groups', '2', '--max-attempts', '4'])
    assert len(result['calls']) == 3
    assert result['summary']['attempted_groups'] == 3 and result['summary']['completed_updates'] == 2
    assert result['summary']['termination_reason'] == 'completed_update_target_reached'
    directory = Path(result['summary']['final_checkpoint'])
    assert directory.parent.name == 'update_0002'
    state = torch.load(directory/'training_state.pt', weights_only=False)
    assert state['extra']['resume_boundary'] == 'after_optimizer_update_with_empty_pending'
    assert 'stopping_mode' not in state['extra']['training_contract']


def test_resume_rejects_cross_mode_changed_target_invalid_progress_and_missing_updates(rig):
    result = rig.run('MFM', ['--sampling-groups', '3'])
    _, state = read_final(result)
    fixed = result['args']
    legacy = rig.parse(rig.base+['--groups', '10', '--max-attempts', '30'])
    with pytest.raises(ValueError, match='contract differs'):
        rig.cli.restore_progress(state, legacy)
    lower = copy.deepcopy(fixed)
    lower.sampling_groups = 2
    with pytest.raises(ValueError, match='contract differs'):
        rig.cli.restore_progress(state, lower)
    higher = copy.deepcopy(fixed)
    higher.sampling_groups = 5
    with pytest.raises(ValueError, match='contract differs'):
        rig.cli.restore_progress(state, higher)
    overflow = copy.deepcopy(state)
    overflow['progress'].update(attempted_groups=4, episodes=16, collapsed_groups=2,
                                collapse_window=[0, 1, 0, 1])
    with pytest.raises(ValueError, match='target is lower'):
        rig.cli.restore_progress(overflow, fixed)
    missing_update = copy.deepcopy(state)
    missing_update['progress']['completed_updates'] = 1
    with pytest.raises(ValueError, match='every mixed group'):
        rig.cli.restore_progress(missing_update, fixed)


@pytest.mark.parametrize('damaged,message', [
    ('marker', 'boundary metadata differs'), ('state', 'boundary metadata differs'),
    ('extra', 'boundary metadata differs'), ('unknown', 'Unsupported resume boundary'),
])
def test_restore_rejects_inconsistent_boundary_tags_before_optimizer_load(rig, damaged, message):
    result = rig.run('M', ['--sampling-groups', '1'])
    directory, state = read_final(result)
    marker = json.loads((directory/'checkpoint.json').read_text())
    old_tag = 'after_update_empty_pending_next_explicit_group_reset'
    if damaged == 'marker':
        marker['boundary'] = old_tag
    else:
        if damaged == 'state':
            state['boundary'] = old_tag
        elif damaged == 'extra':
            state['extra']['resume_boundary'] = 'after_optimizer_update_with_empty_pending'
        else:
            state['extra']['resume_boundary'] = 'unknown_boundary'
        torch.save(state, directory/'training_state.pt')
        marker['files']['training_state.pt'] = dict(bytes=(directory/'training_state.pt').stat().st_size,
            sha256=checkpointing.file_sha256(directory/'training_state.pt'))
    (directory/'checkpoint.json').write_text(json.dumps(marker))
    optimizer = rig.cli.make_optimizer(result['policy'], lr=1e-6, precision='fp32_trainable')
    with pytest.raises(ValueError, match=message):
        rig.cli.restore_training_state(optimizer, directory, policy=result['policy'],
            expected_reference_checkpoint=result['args'].reference_checkpoint, restore_rng=False)
    assert optimizer.state_dict()['state'] == {}


def test_save_rejects_unknown_boundary_without_publishing_a_directory(rig):
    result = rig.run('F', ['--sampling-groups', '1'])
    runtime = SimpleNamespace(policy=result['policy'], preprocessor=Processor('pre'), postprocessor=Processor('post'))
    optimizer = rig.cli.make_optimizer(result['policy'], lr=1e-6, precision='fp32_trainable')
    destination = result['path']/'invalid-boundary'
    with pytest.raises(ValueError, match='Unsupported resume boundary'):
        checkpointing.save_training_checkpoint(runtime, optimizer, destination,
            progress=dict(completed_updates=0), reference_checkpoint=result['args'].reference_checkpoint,
            extra=dict(pending_groups=0, resume_boundary='unknown_boundary'))
    assert not destination.exists()
