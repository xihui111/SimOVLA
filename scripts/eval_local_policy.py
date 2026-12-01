#!/usr/bin/env python
"""Paired single-task evaluation using the verified FP32 local runtime.

Use the same manifest, evaluation seed, renderer and sampler for SFT and RL.
This script never selects a checkpoint from final-test results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from flowvla_rl.libero_rollout import (
    _reset_to_initial_state, _success_from_step, collect_episode,
    make_runtime, observation_digest,
)
from flowvla_rl.smolvla_sde import rollout_autocast


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vlm-config", required=True)
    parser.add_argument("--init-state-manifest", required=True)
    parser.add_argument("--split", choices=("monitor", "test"), required=True)
    parser.add_argument("--seed", type=int, default=41017)
    parser.add_argument("--sampler", choices=("ode", "sde"), default="ode")
    parser.add_argument("--eta", type=float, default=0.4, help="Used only for SDE; ODE has no transition density")
    parser.add_argument("--out", type=Path, required=True, help="New directory; refuses to overwrite an old evaluation")
    args = parser.parse_args(argv)
    if args.eta <= 0:
        parser.error("--eta must be positive for the optional SDE sampler; select --sampler ode for ODE")
    args.checkpoint = str(Path(args.checkpoint).expanduser().resolve())
    args.vlm_config = str(Path(args.vlm_config).expanduser().resolve())
    return args


def assert_eval_contract(runtime):
    config = runtime.policy.config
    expected = {"chunk_size": 50, "n_action_steps": 50, "num_steps": 10,
                "max_action_dim": 32, "max_state_dim": 32, "n_obs_steps": 1}
    actual = {name: getattr(config, name, None) for name in expected}
    if actual != expected or tuple(config.action_feature.shape) != (7,):
        raise ValueError(f"Evaluation policy/control contract differs: {actual}")
    if runtime.env_config.task != "libero_object":
        raise ValueError("This paired protocol is only LIBERO object task 0")


def collect_ode_episode(runtime, *, init_state_id, reset_seed, policy_seed):
    """Fixed-noise ODE, same reset and postprocessors as the SDE collector.

    A dedicated generator pairs the initial latent noise independently of any
    model-specific global RNG consumption. No gradient or optimizer is created.
    """
    from lerobot.envs import preprocess_observation
    from lerobot.utils.constants import ACTION

    assert_eval_contract(runtime)
    runtime.policy.eval()
    runtime.policy.reset()
    observation, _ = _reset_to_initial_state(runtime, init_state_id, reset_seed, soft=False)
    initial_digest = observation_digest(observation)
    device = next(runtime.policy.parameters()).device
    generator = torch.Generator(device=device).manual_seed(policy_seed)
    steps, chunks, success, stopped = 0, 0, False, False
    while steps < 280 and not stopped:
        policy_observation = preprocess_observation(observation)
        policy_observation["task"] = list(runtime.env.call("task_description"))
        policy_observation = runtime.env_preprocessor(policy_observation)
        conditioning = runtime.preprocessor(policy_observation)
        noise = torch.randn((1, 50, 32), dtype=torch.float32, device=device, generator=generator)
        with torch.no_grad(), rollout_autocast(device):
            normalized = runtime.policy.predict_action_chunk(conditioning, noise=noise)
        if tuple(normalized.shape) != (1, 50, 7) or not bool(torch.isfinite(normalized).all()):
            raise RuntimeError("ODE returned nonfinite actions or an unexpected action shape")
        actions = runtime.postprocessor(normalized)
        actions = runtime.env_postprocessor({ACTION: actions})[ACTION]
        if tuple(actions.shape) != (1, 50, 7) or not bool(torch.isfinite(actions).all()):
            raise RuntimeError("Postprocessor returned nonfinite actions or an unexpected shape")
        chunks += 1
        for position in range(min(50, 280 - steps)):
            action_numpy = actions[:, position].detach().cpu().numpy()
            observation, reward, terminated, truncated, info = runtime.env.step(action_numpy)
            steps += 1
            success = _success_from_step(reward, terminated, info)
            stopped = success or bool(np.asarray(terminated).any()) or bool(np.asarray(truncated).any())
            if stopped:
                break
    return dict(success=success, steps=steps, chunks=chunks,
                initial_observation_digest=initial_digest)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n")


def main(argv=None):
    args = parse_args(argv)
    from flowvla_rl.experiment_protocol import load_manifest
    from capture_libero_observation import prepare_libero_config

    manifest = load_manifest(args.init_state_manifest)
    if manifest["suite"] != "libero_object" or manifest["task_id"] != 0:
        raise ValueError("Only the declared LIBERO object task 0 protocol is supported")
    init_ids = manifest[args.split]
    # No environment imports occur before this backend is selected.
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
    args.out.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "out": str(args.out),
              "init_state_ids": init_ids, "manifest_sha256": manifest["sha256"],
              "model_sha256": sha256_file(Path(args.checkpoint) / "model.safetensors"),
              "checkpoint_metadata_sha256": {
                  name: sha256_file(Path(args.checkpoint) / name)
                  for name in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json",
                               "policy_preprocessor_step_5_normalizer_processor.safetensors",
                               "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
                  if (Path(args.checkpoint) / name).is_file()},
              "renderer": os.environ["MUJOCO_GL"], "precision": "fp32_trainable",
              "suite": "libero_object", "task_id": 0, "max_steps": 280,
              "sampler_eta": args.eta if args.sampler == "sde" else None,
              "episode_seed_rule": "reset=seed+init_id; policy=seed+100000+init_id"}
    write_json(args.out / "config.json", config)
    write_json(args.out / "status.json", {"state": "running"})
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    runtime = None
    started = time.perf_counter()
    rows = []
    try:
        prepare_libero_config()
        runtime = make_runtime(args.checkpoint, "libero_object", task_id=0,
                               local_vlm_path=args.vlm_config, local_files_only=True,
                               precision="fp32_trainable")
        assert_eval_contract(runtime)
        write_json(args.out / "runtime_contract.json", runtime.contract_metadata)
        for init_id in init_ids:
            reset_seed, policy_seed = args.seed + init_id, args.seed + 100000 + init_id
            episode_started = time.perf_counter()
            if args.sampler == "ode":
                result = collect_ode_episode(runtime, init_state_id=init_id,
                                             reset_seed=reset_seed, policy_seed=policy_seed)
            else:
                runtime.policy.reset()
                episode = collect_episode(runtime, eta=args.eta, init_state_id=init_id,
                                          reset_seed=reset_seed, policy_seed=policy_seed)
                result = dict(success=bool(episode.success), steps=episode.steps,
                              chunks=len(episode.chunks),
                              initial_observation_digest=episode.initial_observation_digest)
                del episode
            row = dict(init_state_id=init_id, reset_seed=reset_seed, policy_seed=policy_seed,
                       reward=int(result["success"]), **result,
                       wall_s=time.perf_counter() - episode_started)
            rows.append(row)
            with (args.out / "episodes.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        summary = dict(n_episodes=len(rows), successes=sum(row["reward"] for row in rows),
                       success_rate=sum(row["reward"] for row in rows) / len(rows),
                       split=args.split, sampler=args.sampler,
                       eta=args.eta if args.sampler == "sde" else None,
                       seed=args.seed, model_sha256=config["model_sha256"],
                       init_state_ids=init_ids, renderer=config["renderer"],
                       precision="fp32_trainable", runtime_contract=runtime.contract_metadata,
                       checkpoint_metadata_sha256=config["checkpoint_metadata_sha256"],
                       manifest_sha256=manifest["sha256"],
                       elapsed_s=time.perf_counter() - started)
        write_json(args.out / "summary.json", summary)
        write_json(args.out / "status.json", {"state": "complete", **summary})
        print(json.dumps(summary), flush=True)
    except BaseException as exc:
        write_json(args.out / "status.json", dict(state="failed", error=repr(exc),
                                                 completed_episodes=len(rows),
                                                 elapsed_s=time.perf_counter() - started))
        raise
    finally:
        if runtime is not None:
            runtime.close()


if __name__ == "__main__":
    main()
