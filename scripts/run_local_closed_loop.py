"""Bounded local SmolVLA/LIBERO feedback smoke, not a success-rate evaluation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

# Must precede imports that may initialize graphics or Hub clients.
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import numpy as np
import torch
from PIL import Image
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import preprocess_observation
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env
from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor.normalize_processor import NormalizerProcessorStep

from audit_state_contract import validate_state_contract
from capture_libero_observation import prepare_libero_config
from infer_smolvla_once import WEIGHT_SHA, sha256
from libero_control_audit import audit_control, ControlTrace

STATE = "observation.state"
CAMERAS = ("observation.images.camera1", "observation.images.camera2")


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def policy_observation(raw, env_pre, task):
    converted = preprocess_observation(raw)
    converted["task"] = list(task)
    processed = env_pre(converted)
    clean = {STATE: processed[STATE], "task": list(task)}
    for key in CAMERAS:
        clean[key] = processed[key]
        img = clean[key]
        if img.ndim != 4 or img.shape[:2] != (1, 3) or img.dtype != torch.float32:
            raise ValueError(f"Bad image format: {key}")
        if not bool(torch.isfinite(img).all()) or img.min() < 0 or img.max() > 1:
            raise ValueError(f"Bad image range: {key}")
    if tuple(clean[STATE].shape) != (1, 8) or not bool(torch.isfinite(clean[STATE]).all()):
        raise ValueError("Bad real 8D state")
    return clean


def digest_observation(observation):
    h = hashlib.sha256()
    for key in sorted(observation):
        value = observation[key]
        h.update(key.encode())
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            h.update(str((tuple(tensor.shape), tensor.dtype)).encode())
            h.update(tensor.numpy().tobytes())
        else:
            h.update(json.dumps(value, ensure_ascii=False).encode())
    return h.hexdigest()


def camera_image(observation, key):
    pixels = observation[key][0].detach().cpu().permute(1, 2, 0)
    return Image.fromarray(pixels.mul(255).round().to(torch.uint8).numpy())


def save_frame(observation, output, step):
    left, right = (camera_image(observation, key) for key in CAMERAS)
    canvas = Image.new("RGB", (left.width + right.width, left.height))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width, 0))
    path = output / "frames" / f"step-{step:04d}.png"
    canvas.save(path)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init-state-id", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/smolvla-libero-sft-a120aa9"))
    parser.add_argument("--vlm-config", type=Path, default=Path("models/SmolVLM2-500M-Video-Instruct-7b375e1"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/d2-local-closed-loop-20261109"))
    args = parser.parse_args()
    # Local smoke only; preserve suite cap and avoid accidental long experiments.
    if not 1 <= args.max_steps <= 100:
        parser.error("This local smoke accepts 1..100 policy steps")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_root / (("audit-" if args.audit_only else "loop-") + run_id)
    (output / "frames").mkdir(parents=True, exist_ok=False)
    report = {"passed": False, "scope": "control_audit" if args.audit_only else "bounded_feedback_smoke",
              "seed": args.seed, "suite": "libero_object", "task_id": args.task_id,
              "init_state_id": args.init_state_id, "max_policy_steps": args.max_steps,
              "policy_steps": 0, "model_calls": 0, "rl_updates": 0,
              "formal_evaluation": False, "command": [sys.executable, *sys.argv],
              "action_handling": "pass original postprocessed actions unchanged; record existing controller mapping",
              "render_backend": "osmesa", "output": str(output.resolve())}
    json_write(output / "args.json", vars(args))
    env = None
    trace = None
    frames = []
    chunks = []
    steps = []
    started = time.perf_counter()
    try:
        report["libero_setup"] = prepare_libero_config()
        torch.set_num_threads(4)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        report["flowvla_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        report["lerobot_commit"] = subprocess.check_output(
            ["git", "-C", "third_party/lerobot", "rev-parse", "HEAD"], text=True).strip()
        if report["lerobot_commit"] != "30da8e687a6dfc617fcd94afc367ac7071c376ce":
            raise ValueError("Unexpected LeRobot commit")
        cfg_env = LiberoEnv(task="libero_object", task_ids=[args.task_id],
                            observation_height=360, observation_width=360,
                            camera_name_mapping={"agentview_image": "camera1",
                                                 "robot0_eye_in_hand_image": "camera2"})
        built = make_env(cfg_env, n_envs=1, use_async_envs=False)
        env = built[cfg_env.task][args.task_id]
        single = env.envs[0].unwrapped
        if args.init_state_id < 0 or args.init_state_id >= len(single._init_states):
            raise ValueError("Unknown fixed initial state")
        single.init_state_id = args.init_state_id
        reset_started = time.perf_counter()
        raw, _ = env.reset(seed=args.seed)
        report["reset_seconds"] = time.perf_counter() - reset_started
        report["reset_noop_steps"] = single.num_steps_wait
        task = list(env.call("task_description"))
        report["task_text"] = task
        env_pre, env_post = cfg_env.get_env_processors()
        observation = policy_observation(raw, env_pre, task)
        frames.append(save_frame(observation, output, 0))
        torch.save(observation, output / "initial-observation.pt")
        controls = audit_control(single, cfg_env)
        json_write(output / "control-audit.json", controls)
        expected_output_max = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])
        if not controls["use_delta"] or not controls["use_ori"]:
            raise ValueError("The expected relative pose controller is not active")
        np.testing.assert_allclose(controls["input_min"], [-1] * 6, rtol=0, atol=0)
        np.testing.assert_allclose(controls["input_max"], [1] * 6, rtol=0, atol=0)
        np.testing.assert_allclose(controls["output_max"], expected_output_max, rtol=0, atol=1e-12)
        np.testing.assert_allclose(controls["output_min"], -expected_output_max, rtol=0, atol=1e-12)
        for key, expected in [("control_freq", 20), ("control_timestep", 0.05),
                              ("model_timestep", 0.002), ("mujoco_opt_timestep", 0.002)]:
            if abs(controls[key] - expected) > 1e-12:
                raise ValueError(f"Unexpected {key}: {controls[key]}")
        if controls["expected_physics_steps_per_env_step"] != 25:
            raise ValueError("Expected 25 physics substeps")
        print("Control audit:", json.dumps(controls), flush=True)
        if args.audit_only:
            report["passed"] = True
            print("PASS control audit; no policy actions executed", flush=True)
            return

        if not torch.cuda.is_available():
            raise RuntimeError("This local run expects the verified CUDA device")
        if sha256(args.checkpoint / "model.safetensors") != WEIGHT_SHA:
            raise ValueError("SFT checksum mismatch")
        cfg = PreTrainedConfig.from_pretrained(str(args.checkpoint), local_files_only=True)
        if not isinstance(cfg, SmolVLAConfig):
            raise TypeError(type(cfg).__name__)
        cfg.device = "cuda"
        cfg.vlm_model_name = str(args.vlm_config.resolve())
        cfg.load_vlm_weights = False
        cfg.empty_cameras = 1
        cfg.compile_model = False
        if cfg.chunk_size != 50 or cfg.n_action_steps != 50 or cfg.num_steps != 10:
            raise ValueError("Unexpected SFT chunk/execution/integration protocol")
        json_write(output / "resolved-policy-config.json", asdict(cfg))
        report.update(checkpoint_revision="a120aa9b51f8e55db5ad8284e051963c61a2f5ed",
                      checkpoint_sha256=WEIGHT_SHA, chunk_size=50, execution_horizon=50, ode_steps=10)
        torch.cuda.reset_peak_memory_stats()
        load_started = time.perf_counter()
        policy = SmolVLAPolicy.from_pretrained(str(args.checkpoint), config=cfg,
                                               local_files_only=True, strict=True)
        policy.eval()
        policy.reset()
        report["model_load_seconds"] = time.perf_counter() - load_started
        report["strict_load_passed"] = True
        pre, post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=str(args.checkpoint),
            preprocessor_overrides={
                "device_processor": {"device": "cuda"},
                "tokenizer_processor": {"tokenizer_name": str(args.vlm_config.resolve())},
                "rename_observations_processor": {"rename_map": {}}})
        normalizer = next(s for s in pre.steps if isinstance(s, NormalizerProcessorStep))
        stats = normalizer._tensor_stats[STATE]
        (output / "environment.txt").write_text(
            subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
        trace = ControlTrace(single)
        trace.install()
        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        done = False
        success = False
        inference_seconds = []
        step_wall_seconds = []
        step_log = (output / "steps.jsonl").open("w")
        try:
            while len(steps) < args.max_steps and not done:
                # Rebuilt from the latest returned environment observation at every chunk boundary.
                observation = policy_observation(raw, env_pre, task)
                input_digest = digest_observation(observation)
                validate_state_contract(observation[STATE], stats, cfg.max_state_dim)
                conditioning = pre(observation)
                if tuple(conditioning[STATE].shape) != (1, 8):
                    raise ValueError("Processor state width mismatch")
                noise_cpu = torch.randn((1, 50, 32), generator=generator)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    normalized = policy.predict_action_chunk(conditioning, noise=noise_cpu.cuda())
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                inference_seconds.append(elapsed)
                actions = env_post({"action": post(normalized)})["action"].detach().cpu()
                if tuple(actions.shape) != (1, 50, 7) or not bool(torch.isfinite(actions).all()):
                    raise ValueError("Invalid action chunk")
                chunk = {"chunk_id": len(chunks), "input_after_policy_steps": len(steps),
                         "input_sha256": input_digest, "input_state": observation[STATE].tolist(),
                         "inference_seconds": elapsed, "executed": 0}
                torch.save({"normalized_actions": normalized.detach().cpu(), "actions": actions,
                            "initial_noise": noise_cpu, "input_observation": observation},
                           output / f"chunk-{len(chunks):02d}.pt")
                chunks.append(chunk)
                print(f"Chunk {chunk['chunk_id']}: input after {len(steps)} steps, sha={input_digest[:12]}, inference={elapsed:.3f}s", flush=True)
                for pos in range(min(50, args.max_steps - len(steps))):
                    action = actions[:, pos, :].numpy().copy()
                    trace.begin_step()
                    t0 = time.perf_counter()
                    next_raw, reward, terminated, truncated, info = env.step(action)
                    step_elapsed = time.perf_counter() - t0
                    step_wall_seconds.append(step_elapsed)
                    terminated_value = bool(np.asarray(terminated).any())
                    truncated_value = bool(np.asarray(truncated).any())
                    done = terminated_value or truncated_value
                    is_success = bool(np.asarray(info.get("is_success", False)).any())
                    success = success or is_success
                    execution = trace.end_step()
                    if not done:
                        delta_time = execution["sim_time_after"] - execution["sim_time_before"]
                        if abs(delta_time - 0.05) > 1e-7:
                            raise ValueError(f"Unexpected sim step duration: {delta_time}")
                        if execution["arm_goal_calls"] != 1 or execution["gripper_format_calls"] != 25:
                            raise ValueError(f"Unexpected control call counts: {execution}")
                    next_observation = policy_observation(next_raw, env_pre, task)
                    if not bool(torch.isfinite(next_observation[STATE]).all()):
                        raise ValueError("Nonfinite returned state")
                    row = {"policy_step": len(steps) + 1, "chunk_id": chunk["chunk_id"],
                           "chunk_position": pos, "raw_action": action[0].tolist(),
                           "raw_arm_out_of_range": bool((np.abs(action[0, :6]) > 1).any()),
                           "raw_gripper_out_of_range": bool(abs(float(action[0, 6])) > 1),
                           "state_before": observation[STATE].tolist() if pos == 0 else steps[-1]["state_after"],
                           "state_after": next_observation[STATE].tolist(),
                           "next_policy_observation_sha256": digest_observation(next_observation),
                           "reward": np.asarray(reward).tolist(), "terminated": terminated_value,
                           "env_truncated": truncated_value, "success": is_success,
                           "wall_seconds": step_elapsed, "execution": execution,
                           "terminal_internal_reset_possible": done}
                    step_log.write(json.dumps(row) + "\n")
                    step_log.flush()
                    steps.append(row)
                    report["policy_steps"] = len(steps)
                    chunk["executed"] += 1
                    raw = next_raw
                    if len(steps) % 5 == 0 or done or len(steps) == args.max_steps:
                        frames.append(save_frame(next_observation, output, len(steps)))
                    if done:
                        # LeRobot may have already reset the internal sim. Do not step it again.
                        break
                report["model_calls"] = len(chunks)
                json_write(output / "chunks.json", chunks)
        finally:
            step_log.close()

        if len(chunks) >= 2:
            if chunks[1]["input_after_policy_steps"] != 50:
                raise ValueError("Replanning did not occur after the original 50-action horizon")
            if chunks[1]["input_sha256"] != steps[49]["next_policy_observation_sha256"]:
                raise ValueError("Second inference did not use the latest feedback")
            if chunks[1]["input_sha256"] == chunks[0]["input_sha256"]:
                raise ValueError("Policy observation did not change")
        report.update({
            "passed": len(steps) > 0 and (len(chunks) >= 2 or success),
            "success_in_short_window": success, "feedback_replanning_verified": len(chunks) >= 2,
            "stop_reason": "environment_terminal" if done else "local_step_cap",
            "local_step_cap_reached": len(steps) == args.max_steps and not done,
            "model_calls": len(chunks), "policy_steps": len(steps),
            "inference_seconds": inference_seconds, "env_step_wall_seconds_total": sum(step_wall_seconds),
            "expected_sim_policy_seconds": len(steps) * 0.05,
            "raw_arm_out_of_range_steps": sum(s["raw_arm_out_of_range"] for s in steps),
            "raw_gripper_out_of_range_steps": sum(s["raw_gripper_out_of_range"] for s in steps),
            "initial_state": steps[0]["state_before"], "final_state": steps[-1]["state_after"],
            "gpu": torch.cuda.get_device_name(),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2})
        if frames:
            frames[0].save(output / "closed-loop.gif", save_all=True, append_images=frames[1:],
                           duration=250, loop=0)
        if not report["passed"]:
            raise RuntimeError("No verified feedback replan in this short window")
        print(f"PASS bounded closed loop: steps={len(steps)}, model_calls={len(chunks)}, success={success}", flush=True)
    except BaseException as exc:
        report["passed"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        if trace is not None:
            trace.restore()
        if env is not None:
            try:
                env.close()
                report["environment_closed"] = True
            except Exception as exc:
                report["environment_closed"] = False
                report["passed"] = False
                report["close_error"] = f"{type(exc).__name__}: {exc}"
        report["wall_seconds"] = time.perf_counter() - started
        json_write(output / "run-report.json", report)
        print("Saved:", output, flush=True)


if __name__ == "__main__":
    main()
