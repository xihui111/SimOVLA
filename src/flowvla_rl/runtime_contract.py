"""Checks at the real LIBERO collector boundary; no action or SDE changes."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

STATE = "observation.state"
CAMERAS = ("observation.images.camera1", "observation.images.camera2")
POLICY_INPUT_KEYS = (STATE, *CAMERAS, "task")


def validate_state_statistics(stats: dict[str, Any]) -> dict[str, Any]:
    for key in ("mean", "std"):
        if key not in stats:
            raise ValueError(f"Missing state normalization statistic: {key}")
        tensor = torch.as_tensor(stats[key])
        if tuple(tensor.shape) != (8,) or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"State {key} must be finite with shape [8]")
    if bool((torch.as_tensor(stats["std"]) < 0).any()):
        raise ValueError("State standard deviations must be nonnegative")
    return {"state_statistics_shape": [8], "state_statistics_finite": True}


def validate_control_protocol(env: Any, env_config: Any) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Inspect the currently selected real environment after its first reset."""
    if not hasattr(env, "envs") or len(env.envs) != 1:
        raise TypeError("The LIBERO runtime contract expects a one-env vector")
    single = env.envs[0].unwrapped
    if single._env is None:
        raise RuntimeError("Reset the real LIBERO environment before preprocessing observations")
    rs = single._env.env
    if len(rs.robots) != 1:
        raise ValueError("The validated runtime expects one Panda robot")
    robot = rs.robots[0]
    ctrl, gripper = robot.controller, robot.gripper
    if type(ctrl).__name__ != "OperationalSpaceController" or type(gripper).__name__ != "PandaGripper":
        raise ValueError("The validated OSC_POSE/PandaGripper controller stack is not active")
    if ctrl.control_dim != 6 or gripper.dof != 1 or not ctrl.use_delta or not ctrl.use_ori:
        raise ValueError("Expected a relative 6D pose controller and one gripper command")
    values = {
        "control_freq": float(rs.control_freq),
        "robot_control_freq": float(robot.control_freq),
        "controller_control_freq": float(ctrl.control_freq),
        "control_timestep": float(rs.control_timestep),
        "model_timestep": float(rs.model_timestep),
        "mujoco_opt_timestep": float(rs.sim.model.opt.timestep),
    }
    expected = {"control_freq": 20.0, "robot_control_freq": 20.0,
                "controller_control_freq": 20.0, "control_timestep": 0.05,
                "model_timestep": 0.002, "mujoco_opt_timestep": 0.002}
    for key, value in expected.items():
        if abs(values[key] - value) > 1e-12:
            raise ValueError(f"Unexpected control protocol {key}: {values[key]}")
    for name, value in [("input_min", [-1.0] * 6), ("input_max", [1.0] * 6),
                        ("output_min", [-0.05] * 3 + [-0.5] * 3),
                        ("output_max", [0.05] * 3 + [0.5] * 3)]:
        actual = np.asarray(getattr(ctrl, name))
        if actual.shape != (6,) or not np.isfinite(actual).all() or not np.allclose(actual, value, rtol=0, atol=1e-12):
            raise ValueError(f"Unexpected controller {name}: {actual}")
        values[name] = actual.tolist()
    physical_steps = int(rs.control_timestep / rs.model_timestep)
    if physical_steps != 25 or abs(float(gripper.speed) - 0.01) > 1e-12:
        raise ValueError("Unexpected physics-substep or Panda gripper protocol")
    indices = [rs.sim.model.actuator_name2id(name) for name in gripper.actuators]
    ctrlrange = np.asarray(rs.sim.model.actuator_ctrlrange[indices])
    if ctrlrange.shape != (2, 2) or not np.allclose(
        ctrlrange, [[0.0, 0.04], [-0.04, 0.0]], rtol=0, atol=1e-12
    ):
        raise ValueError(f"Unexpected Panda gripper actuator ranges: {ctrlrange}")
    signature = (id(single), id(rs.sim), id(ctrl), id(gripper))
    values.update({
        "controller_class": f"{type(ctrl).__module__}.{type(ctrl).__name__}",
        "gripper_class": f"{type(gripper).__module__}.{type(gripper).__name__}",
        "use_delta": True, "use_ori": True, "physics_steps_per_control_step": physical_steps,
        "env_config_fps_metadata": env_config.fps,
        "render_fps_metadata": single.metadata.get("render_fps"),
        "gripper_speed_per_format_call": float(gripper.speed),
        "gripper_actuator_ctrlrange": ctrlrange.tolist(),
        "action_handling": "unchanged raw postprocessed actions; existing OSC clip/scale and Panda sign mapping",
    })
    return signature, values


class RuntimeInputContract:
    """Wrap only make_runtime's real env processor; hand-built test runtimes stay untouched."""

    def __init__(self, pipeline: Any, runtime: Any, state_stats: Callable[[], dict[str, Any]]):
        self.pipeline = pipeline
        self.runtime = runtime
        self.state_stats = state_stats
        self._control_signatures: dict[int, tuple[int, ...]] = {}

    @property
    def steps(self):
        return self.pipeline.steps

    def __call__(self, observation: dict[str, Any]) -> dict[str, Any]:
        # select_task changes runtime.env; no stale closure over the first task's environment.
        signature, controls = validate_control_protocol(self.runtime.env, self.runtime.env_config)
        task_id = int(self.runtime.task_id)
        metadata = self.runtime.contract_metadata
        if self._control_signatures.get(task_id) != signature:
            self._control_signatures[task_id] = signature
            metadata["controls_by_task"][str(task_id)] = controls
            metadata["control_checks"] += 1
        processed = self.pipeline(observation)
        if not isinstance(processed, dict):
            raise TypeError("LIBERO env preprocessing must return a dictionary")
        missing = set(POLICY_INPUT_KEYS) - set(processed)
        if missing:
            raise ValueError(f"Missing policy observation keys: {sorted(missing)}")
        clean = {key: processed[key] for key in POLICY_INPUT_KEYS}
        state = clean[STATE]
        validate_state_statistics(self.state_stats())
        if not isinstance(state, torch.Tensor) or tuple(state.shape) != (1, 8) or not bool(torch.isfinite(state).all()):
            raise ValueError("Real LIBERO state must be finite with shape [1,8]")
        if not state.is_floating_point():
            raise TypeError("LIBERO state must be floating point")
        task = clean["task"]
        if not isinstance(task, (list, tuple)) or len(task) != 1 or not isinstance(task[0], str) or not task[0].strip():
            raise ValueError("The one-env LIBERO task must contain one nonempty string")
        for key in CAMERAS:
            image = clean[key]
            expected_shape = (1, 3, self.runtime.env_config.observation_height,
                              self.runtime.env_config.observation_width)
            if not isinstance(image, torch.Tensor) or tuple(image.shape) != expected_shape or image.dtype != torch.float32:
                raise ValueError(f"Unexpected real camera tensor: {key}")
            if not bool(torch.isfinite(image).all()) or image.min() < 0 or image.max() > 1:
                raise ValueError(f"Camera must be finite float32 in [0,1]: {key}")
        metadata["observation_checks"] += 1
        metadata["actual_state_shape"] = list(state.shape)
        metadata["policy_input_keys"] = list(POLICY_INPUT_KEYS)
        dropped = set(metadata["dropped_observation_keys"]) | (set(processed) - set(clean))
        metadata["dropped_observation_keys"] = sorted(dropped)
        return clean
