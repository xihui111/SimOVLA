"""Only for CPU integration tests: run the real CLI with a two-scalar policy."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from safetensors.torch import load_model, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_sampling_group_stop import TinyPolicy
from flowvla_rl import checkpointing

source = Path(sys.argv[1]).resolve()
sys.argv = sys.argv[1:]
spec = importlib.util.spec_from_file_location('budget_fixture_cli', source)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class Processor:
    def __init__(self, pre):
        self.pre = pre
    def save_pretrained(self, directory):
        directory = Path(directory)
        name = 'policy_preprocessor' if self.pre else 'policy_postprocessor'
        tensor = 'policy_preprocessor_step_5_normalizer_processor.safetensors' if self.pre else 'policy_postprocessor_step_0_unnormalizer_processor.safetensors'
        (directory/(name+'.json')).write_text('{}')
        save_file({'fixture': torch.ones(1)}, str(directory/tensor))


def runtime(current, *a, **k):
    policy = TinyPolicy()
    load_model(policy, str(Path(current)/'model.safetensors'))
    return SimpleNamespace(policy=policy, preprocessor=Processor(True), postprocessor=Processor(False),
        select_task=lambda task: None, close=lambda: None)


def collect(runtime, **kwargs):
    observer = kwargs['interaction_observer']
    observer.started()
    attempt = kwargs['episode_id_start']//4+1
    episodes = []
    for i in range(4):
        episode = observer.episode(i)
        episode.before_step()
        episode.after_step()
        episode.completed(1)
        episodes.append(SimpleNamespace(success=attempt % 2 == 1 and i == 0, steps=1, chunks=[]))
    observer.collected()
    return episodes, [object()]


def optimize(policy, reference, chunks, optimizer, **kwargs):
    loss = policy.weight.square().sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return dict(loss=float(loss.detach()), pg_loss=0., kl=0., ratio_mean=1., clip_fraction=0.,
        grad_norm=.5, optimizer_steps=1., chunks=1.)


save_original = cli.save_training_checkpoint
restore_original = cli.restore_training_state
def save(runtime, optimizer, directory, **kwargs):
    sha = checkpointing.file_sha256(Path(kwargs['reference_checkpoint'])/'model.safetensors')
    return save_original(runtime, optimizer, directory, reference_sha256=sha, **kwargs)
def restore(optimizer, directory, **kwargs):
    sha = checkpointing.file_sha256(Path(kwargs['expected_reference_checkpoint'])/'model.safetensors')
    return restore_original(optimizer, directory, expected_reference_sha256=sha, **kwargs)


cli.make_runtime = runtime
cli.fixed_reference_from_sft = lambda *a, **k: TinyPolicy().requires_grad_(False)
cli.collect_group = collect
cli.optimize_grpo = optimize
cli.save_training_checkpoint = save
cli.restore_training_state = restore
cli.resource_summary = lambda: {'cpu_fixture_only': True}
cli.main()
