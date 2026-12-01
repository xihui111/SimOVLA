"""Trace Task1 training without editing the frozen trainer or learner."""
import functools
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time


def main():
    import numpy as np
    from flowvla_rl import checkpointing
    from flowvla_rl import libero_rollout as rollout
    from flowvla_rl import training
    import torch

    entry = Path(sys.argv[1]).resolve()
    target = Path(os.environ["FOLLOWUP_PROFILE_DIR"])
    target.mkdir()
    detail = os.environ["FOLLOWUP_PERF_DETAIL"] == "1"
    groups = []
    current = None
    action_hash = None
    inside_env = False
    timers = {}
    saves = []
    render_hook = False

    def sync():
        if detail:
            torch.cuda.synchronize()

    def wrap_timer(fn, key, synchronize=False):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            if synchronize:
                sync()
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                if synchronize:
                    sync()
                timers[key] = timers.get(key, 0.0) + time.perf_counter() - start
        return wrapped

    original_runtime = rollout.make_runtime
    original_episode = rollout.collect_episode
    original_group = rollout.collect_group
    original_optimize = training.optimize_grpo
    original_save = checkpointing.save_training_checkpoint

    @functools.wraps(original_runtime)
    def make_runtime(*args, **kwargs):
        nonlocal render_hook
        runtime = original_runtime(*args, **kwargs)
        env_step = runtime.env.step

        def step(action, *call, **opts):
            nonlocal inside_env
            arr = np.asarray(action)
            if action_hash is None or arr.shape != (1, 7) or not np.isfinite(arr).all():
                raise ValueError("Unexpected action boundary during performance audit")
            action_hash.update(str(arr.dtype).encode())
            action_hash.update(arr.tobytes())
            start = time.perf_counter() if detail else None
            inside_env = True
            try:
                return env_step(action, *call, **opts)
            finally:
                inside_env = False
                if detail:
                    timers["env_step_s"] = timers.get("env_step_s", 0.0) + time.perf_counter() - start

        runtime.env.step = step
        if detail:
            # The same robosuite MjSim.render boundary used by the previous P3 profile.
            from robosuite.utils.binding_utils import MjSim
            render = MjSim.render
            timed_render = wrap_timer(render, "sim_render_within_env_step_s")

            def render_step(sim, *call, **opts):
                return (timed_render if inside_env else render)(sim, *call, **opts)

            MjSim.render = render_step
            render_hook = True
        return runtime

    @functools.wraps(original_episode)
    def episode(*args, **kwargs):
        nonlocal action_hash
        action_hash = hashlib.sha256()
        try:
            result = original_episode(*args, **kwargs)
            current["episodes"].append({"steps": result.steps, "success": result.success,
                "initial_observation": result.initial_observation_digest, "initial_control":
                result.initial_control_digest, "action_sha256": action_hash.hexdigest()})
            return result
        finally:
            action_hash = None

    @functools.wraps(original_group)
    def collect(*args, **kwargs):
        nonlocal current
        timers.clear()
        current = {"group": len(groups) + 1, "init_state_id": kwargs["init_state_id"],
                   "reset_seed": kwargs["reset_seed"], "policy_seed_start": kwargs["policy_seed"], "episodes": []}
        groups.append(current)
        start = time.perf_counter()
        try:
            return original_group(*args, **kwargs)
        finally:
            current["collection_s"] = time.perf_counter() - start
            current["stages"] = dict(timers)
            current["update_s"] = 0.0

    @functools.wraps(original_optimize)
    def update(*args, **kwargs):
        sync()
        start = time.perf_counter()
        try:
            return original_optimize(*args, **kwargs)
        finally:
            sync()
            current["update_s"] = time.perf_counter() - start

    @functools.wraps(original_save)
    def save(*args, **kwargs):
        start = time.perf_counter()
        try:
            return original_save(*args, **kwargs)
        finally:
            saves.append(time.perf_counter() - start)

    rollout.make_runtime = make_runtime
    rollout.collect_episode = episode
    rollout.collect_group = collect
    training.optimize_grpo = update
    checkpointing.save_training_checkpoint = save
    if detail:
        rollout.prepare_policy_prefix = wrap_timer(rollout.prepare_policy_prefix, "policy_prefix_s", True)
        rollout.sample_sde_chunk = wrap_timer(rollout.sample_sde_chunk, "policy_sde_s", True)
    sys.argv = [str(entry), *sys.argv[2:]]
    begin = time.perf_counter()
    complete = False
    try:
        runpy.run_path(str(entry), run_name="__main__")
        complete = True
    finally:
        report = {"complete": complete, "device_synchronized_detail": detail, "render_hook_installed": render_hook,
                  "omp_threads": os.environ.get("OMP_NUM_THREADS"), "effective_torch_threads": torch.get_num_threads(),
                  "trainer_wall_s": time.perf_counter() - begin, "save_s": saves, "groups": groups}
        (target / "trace.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
