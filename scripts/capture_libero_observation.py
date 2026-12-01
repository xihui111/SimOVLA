"""Capture one real LIBERO reset observation; no model inference or policy actions."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import time
import traceback


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shape_tree(value):
    if isinstance(value, dict):
        return {k: shape_tree(v) for k, v in value.items()}
    if hasattr(value, "shape"):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    return str(type(value).__name__)


def prepare_libero_config() -> dict:
    # Locate the package without importing libero.libero, whose first import calls input().
    import yaml

    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("hf-libero is not installed in this interpreter")
    package_root = Path(next(iter(spec.submodule_search_locations))) / "libero"
    for name in ("bddl_files", "init_files"):
        if not (package_root / name).is_dir():
            raise FileNotFoundError(f"Missing installed LIBERO directory: {package_root / name}")
    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", str(Path.home() / ".libero"))).expanduser()
    config_path = config_dir / "config.yaml"
    created = False
    if not config_path.exists():
        datasets = Path.home() / "data/datasets/libero"
        datasets.mkdir(parents=True, exist_ok=True)
        config_dir.mkdir(parents=True, exist_ok=True)
        values = {
            "benchmark_root": str(package_root),
            "bddl_files": str(package_root / "bddl_files"),
            "init_states": str(package_root / "init_files"),
            "datasets": str(datasets),
            "assets": str(package_root / "assets"),
        }
        # Exclusive creation preserves any existing user config, including races.
        try:
            with config_path.open("x") as stream:
                yaml.safe_dump(values, stream)
            created = True
        except FileExistsError:
            pass
    values = yaml.safe_load(config_path.read_text())
    for key in ("benchmark_root", "bddl_files", "init_states", "datasets", "assets"):
        if key not in values:
            raise ValueError(f"Existing LIBERO config lacks {key}: {config_path}")
    # hf-libero 0.1.4 checks its package assets directory before using its legacy downloader.
    # Root setup prefetches a fixed assets revision and links that directory here.
    package_assets = package_root / "assets"
    if not package_assets.is_dir():
        raise FileNotFoundError(
            f"LIBERO local assets missing: {package_assets}. Prefetch lerobot/libero-assets "
            "at a fixed revision and link the package assets path before capture; "
            "this avoids the old helper's local_dir_use_symlinks argument with Hub>=1."
        )
    return {"config_path": str(config_path), "created": created,
            "package_root": str(package_root), "package_assets": str(package_assets.resolve()),
            "configured_paths": values}


def git_head(root: Path) -> str:
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/d2-local-inference-20261108"))
    parser.add_argument("--suite", default="libero_object")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--init-state-id", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=360,
                        help="Match FlowVLA-RL's current LiberoEnv config default")
    args = parser.parse_args()
    if args.image_size < 16 or args.init_state_id < 0:
        parser.error("image-size must be >=16 and init-state-id nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)

    # Set rendering backend BEFORE importing MuJoCo or any package that imports it.
    if os.environ.get("MUJOCO_GL", "osmesa") != "osmesa":
        raise ValueError("This local capture specifically validates MUJOCO_GL=osmesa")
    if os.environ.get("PYOPENGL_PLATFORM", "osmesa") != "osmesa":
        raise ValueError("Set PYOPENGL_PLATFORM=osmesa for this local capture")
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    report = {"passed": False, "scope": "single real LIBERO reset and official env preprocessing",
              "suite": args.suite, "task_id": args.task_id, "seed": args.seed,
              "requested_init_state_id": args.init_state_id, "render_backend": "osmesa",
              "policy_actions_executed": 0, "full_episode_run": False}
    started = time.perf_counter()
    env = None
    active_error = None
    try:
        report["libero_setup"] = prepare_libero_config()
        import numpy as np
        import torch
        from PIL import Image
        import lerobot
        from lerobot.envs import preprocess_observation
        from lerobot.envs.configs import LiberoEnv
        from lerobot.envs.factory import make_env

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.set_num_threads(4)
        report["flowvla_commit"] = git_head(Path(__file__).resolve().parents[1])
        report["lerobot_commit"] = git_head(Path(lerobot.__file__).resolve().parents[2])
        if report["lerobot_commit"] != "30da8e687a6dfc617fcd94afc367ac7071c376ce":
            raise ValueError("Unexpected LeRobot source revision")

        cfg = LiberoEnv(task=args.suite, task_ids=[args.task_id],
                        observation_height=args.image_size, observation_width=args.image_size,
                        camera_name_mapping={"agentview_image": "camera1",
                                             "robot0_eye_in_hand_image": "camera2"})
        built = make_env(cfg, n_envs=1, use_async_envs=False)
        env = built[args.suite][args.task_id]
        single = env.envs[0].unwrapped
        if single._init_states is None or args.init_state_id >= len(single._init_states):
            raise ValueError("Requested fixed initial state does not exist")
        single.init_state_id = args.init_state_id
        report["actual_init_state_id_before_reset"] = int(single.init_state_id)
        report["reset_noop_settling_steps"] = int(single.num_steps_wait)
        reset_started = time.perf_counter()
        raw, _ = env.reset(seed=args.seed)
        report["reset_seconds"] = time.perf_counter() - reset_started
        report["raw_observation"] = shape_tree(raw)

        converted = preprocess_observation(raw)
        descriptions = list(env.call("task_description"))
        if len(descriptions) != 1 or not descriptions[0]:
            raise ValueError("Expected one nonempty task description")
        converted["task"] = descriptions
        env_pre, _ = cfg.get_env_processors()
        processed = env_pre(converted)
        state = processed["observation.state"]
        if tuple(state.shape) != (1, 8) or not bool(torch.isfinite(state).all()):
            raise ValueError(f"Expected finite [1,8] state, got {state.shape}")
        robot = converted["observation.robot_state"]
        axis = env_pre.steps[0]._quat2axisangle(robot["eef"]["quat"])
        expected = torch.cat((robot["eef"]["pos"], axis, robot["gripper"]["qpos"]), dim=-1).float()
        torch.testing.assert_close(state, expected, rtol=0, atol=0)

        camera_keys = ["observation.images.camera1", "observation.images.camera2"]
        policy_observation = {"observation.state": state.detach().cpu().clone(),
                              "task": descriptions}
        image_reports = {}
        for index, key in enumerate(camera_keys, start=1):
            image = processed[key]
            if tuple(image.shape) != (1, 3, args.image_size, args.image_size):
                raise ValueError(f"Unexpected image shape: {key} {image.shape}")
            if not bool(torch.isfinite(image).all()) or image.min() < 0 or image.max() > 1:
                raise ValueError(f"Image must be finite float in [0,1]: {key}")
            torch.testing.assert_close(image, torch.flip(converted[key], dims=[2, 3]), rtol=0, atol=0)
            if float(image.std()) == 0:
                raise ValueError(f"Uniform image, rendering needs inspection: {key}")
            policy_observation[key] = image.detach().cpu().clone()
            image_path = args.output / f"camera{index}.png"
            pixels = image[0].permute(1, 2, 0).mul(255).round().to(torch.uint8).cpu().numpy()
            Image.fromarray(pixels).save(image_path)
            image_reports[key] = {"shape": list(image.shape), "range": [float(image.min()), float(image.max())],
                                  "std": float(image.std()), "png": image_path.name,
                                  "sha256": sha256(image_path), "official_180deg_flip_verified": True}

        allowed_keys = {"observation.state", "task", *camera_keys}
        if set(policy_observation) != allowed_keys:
            raise ValueError("Unexpected policy input keys")
        observation_path = args.output / "policy-observation.pt"
        torch.save(policy_observation, observation_path)
        report.update(
            passed=True, task_description=descriptions[0],
            preprocessed_observation=shape_tree(policy_observation), images=image_reports,
            raw_eef_pos=robot["eef"]["pos"].cpu().tolist(),
            raw_eef_quat_xyzw=robot["eef"]["quat"].cpu().tolist(),
            converted_axis_angle=axis.cpu().tolist(),
            raw_gripper_qpos=robot["gripper"]["qpos"].cpu().tolist(),
            state=state.cpu().tolist(), state_order_verified=True, allfinite=True,
            policy_input_keys=sorted(policy_observation), no_success_or_reward_in_policy_input=True,
            observation_file=observation_path.name, observation_sha256=sha256(observation_path),
            action_space={"shape": list(single.action_space.shape),
                          "low": single.action_space.low.tolist(), "high": single.action_space.high.tolist()},
        )
        print("PASS: real LIBERO reset -> two camera tensors + finite state [1,8] + task text", flush=True)
        print("Task:", descriptions[0], flush=True)
        print("Saved:", observation_path, flush=True)
    except BaseException as exc:
        active_error = exc
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        if env is not None:
            try:
                env.close()
                report["environment_closed"] = True
            except Exception as exc:
                report["environment_closed"] = False
                report["close_error"] = f"{type(exc).__name__}: {exc}"
                if active_error is None:
                    report["passed"] = False
                    raise
            finally:
                report["total_seconds"] = time.perf_counter() - started
                (args.output / "observation-report.json").write_text(json.dumps(report, indent=2) + "\n")
        else:
            report["total_seconds"] = time.perf_counter() - started
            (args.output / "observation-report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
