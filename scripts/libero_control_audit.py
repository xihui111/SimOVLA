"""Read-only observations of the existing LIBERO/robosuite control path.

No action clipping, additional controller calls on live objects, or simulation steps.
Sources: lerobot/envs/libero.py:354; robosuite controllers/osc.py:202,
controllers/base_controller.py:104, robots/single_arm.py:216,
robots/manipulator.py:16, models/grippers/panda_gripper.py:43.
"""
from __future__ import annotations

import copy
import inspect
import numpy as np

_MISSING = object()


def _json(value):
    if isinstance(value, np.ndarray):
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite value in control audit")
        return value.tolist()
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("Nonfinite scalar in control audit")
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    return value


def _class_name(obj):
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def _parts(single):
    if single._env is None:
        raise RuntimeError("Control audit requires a completed real reset")
    rs = single._env.env
    if len(rs.robots) != 1:
        raise ValueError("This diagnostic expects exactly one robot")
    robot = rs.robots[0]
    return rs, robot, robot.controller, robot.gripper


def _actuator_indices(rs, gripper):
    return [rs.sim.model.actuator_name2id(name) for name in gripper.actuators]


def _snapshot(single):
    rs, robot, ctrl, gripper = _parts(single)
    sim = rs.sim
    site = int(robot.eef_site_id)
    idx = _actuator_indices(rs, gripper)
    return _json({
        "sim_time": float(sim.data.time),
        "rs_cur_time": float(rs.cur_time),
        "rs_timestep": int(rs.timestep),
        "eef_pos_world": np.array(sim.data.site_xpos[site], copy=True),
        "eef_orientation_world": np.array(sim.data.site_xmat[site], copy=True).reshape(3, 3),
        "gripper_qpos": np.array(sim.data.qpos[robot._ref_gripper_joint_pos_indexes], copy=True),
        "gripper_internal_command": np.array(gripper.current_action, copy=True),
        "gripper_actuator_indices": idx,
        "gripper_actuator_ctrl": np.array(sim.data.ctrl[idx], copy=True),
        "controller_class": _class_name(ctrl),
        "gripper_class": _class_name(gripper),
    })


def _scaled_formula(ctrl, action):
    """Pure computation equivalent to base_controller.scale_action; no live call."""
    raw = np.array(action, dtype=float, copy=True)
    low = np.asarray(ctrl.input_min, dtype=float)
    high = np.asarray(ctrl.input_max, dtype=float)
    out_low = np.asarray(ctrl.output_min, dtype=float)
    out_high = np.asarray(ctrl.output_max, dtype=float)
    if raw.shape != (ctrl.control_dim,) or not np.isfinite(raw).all():
        raise ValueError(f"Unexpected/nonfinite arm action: {raw.shape}")
    if np.any(high == low):
        raise ValueError("Controller input limits have zero width")
    clipped = np.clip(raw, low, high)
    scale = np.abs(out_high - out_low) / np.abs(high - low)
    scaled = (clipped - (high + low) / 2) * scale + (out_high + out_low) / 2
    return {"raw_arm_action": raw, "clipped_arm_action": clipped,
            "scaled_arm_delta": scaled}


def _source(method):
    return {"path": inspect.getsourcefile(method),
            "line": int(inspect.getsourcelines(method)[1])}


def audit_control(single, env_config):
    """Return actual runtime parameters; probes use independent shallow copies."""
    rs, robot, ctrl, gripper = _parts(single)
    if ctrl.control_dim != 6 or gripper.dof != 1:
        raise ValueError("Expected the selected 6D arm + 1D Panda gripper contract")
    sim = rs.sim
    indices = _actuator_indices(rs, gripper)
    live_internal_before = np.array(gripper.current_action, copy=True)
    raw = np.array([-1.03], dtype=float)
    clipped = np.clip(raw, -1.0, 1.0)
    probe_raw, probe_clip = copy.copy(gripper), copy.copy(gripper)
    probe_raw.current_action = live_internal_before.copy()
    probe_clip.current_action = live_internal_before.copy()
    # Class lookup bypasses any temporary instance wrapper on the live object.
    raw_result = type(gripper).format_action(probe_raw, raw)
    clip_result = type(gripper).format_action(probe_clip, clipped)
    if not np.array_equal(raw_result, clip_result):
        raise AssertionError("Gripper raw/clip equivalence did not hold")
    if not np.array_equal(gripper.current_action, live_internal_before):
        raise AssertionError("Copy probe changed the live gripper state")
    arm_probe = np.array([0.2, -0.4, 1.1, 0.1, -0.2, 1.1])
    ctrl_copy = copy.copy(ctrl)
    actual_copy_scaled = type(ctrl).scale_action(ctrl_copy, arm_probe)
    formula = _scaled_formula(ctrl, arm_probe)
    np.testing.assert_allclose(actual_copy_scaled, formula["scaled_arm_delta"], rtol=0, atol=0)
    model_dt = float(rs.model_timestep)
    control_dt = float(rs.control_timestep)
    if model_dt <= 0 or control_dt <= 0:
        raise ValueError("Invalid control/simulation timestep")
    return _json({
        "environment_class": _class_name(rs), "robot_class": _class_name(robot),
        "controller_class": _class_name(ctrl), "gripper_class": _class_name(gripper),
        "controller_name": getattr(ctrl, "name", None),
        "env_config_fps_metadata": env_config.fps,
        "render_fps_metadata": single.metadata.get("render_fps"),
        "control_freq": float(rs.control_freq),
        "robot_control_freq": float(robot.control_freq),
        "controller_control_freq": float(ctrl.control_freq),
        "control_timestep": control_dt,
        "model_timestep": model_dt,
        "mujoco_opt_timestep": float(sim.model.opt.timestep),
        "expected_physics_steps_per_env_step": int(control_dt / model_dt),
        "expected_sim_time_per_env_step": int(control_dt / model_dt) * float(sim.model.opt.timestep),
        "use_delta": bool(ctrl.use_delta), "use_ori": bool(ctrl.use_ori),
        "impedance_mode": ctrl.impedance_mode,
        "controller_control_dim": int(ctrl.control_dim),
        "input_min": ctrl.input_min, "input_max": ctrl.input_max,
        "output_min": ctrl.output_min, "output_max": ctrl.output_max,
        "position_limits": ctrl.position_limits, "orientation_limits": ctrl.orientation_limits,
        "action_space_low": single.action_space.low, "action_space_high": single.action_space.high,
        "gripper_dof": int(gripper.dof), "gripper_speed_per_format_call": float(gripper.speed),
        "gripper_actuator_indices": indices,
        "gripper_actuator_names": list(gripper.actuators),
        "gripper_actuator_ctrlrange": np.array(sim.model.actuator_ctrlrange[indices], copy=True),
        "gripper_internal_command": live_internal_before,
        "gripper_raw_clip_probe": {
            "raw": raw, "clipped": clipped, "internal_before": live_internal_before,
            "formatted_raw": raw_result, "formatted_clipped": clip_result,
            "equal": True, "live_state_unchanged": True,
        },
        "arm_scaling_copy_probe": {**formula, "copy_scale_action_result": actual_copy_scaled,
                                   "formula_matches": True},
        "reset_noop_steps": int(single.num_steps_wait),
        "suite_max_episode_steps": int(single._max_episode_steps),
        "robosuite_horizon": int(rs.horizon), "robosuite_ignore_done": bool(rs.ignore_done),
        "initial_snapshot": _snapshot(single),
        "source": {"set_goal": _source(type(ctrl).set_goal),
                   "scale_action": _source(type(ctrl).scale_action),
                   "gripper_format_action": _source(type(gripper).format_action)},
    })


class ControlTrace:
    """Temporarily wrap actual methods; invoke each original exactly once."""

    def __init__(self, single):
        self.single = single
        self.rs, self.robot, self.ctrl, self.gripper = _parts(single)
        self.sim = self.rs.sim
        self._installed = False
        self._active = False
        self._step = None
        self._original_attrs = {}

    def install(self):
        if self._installed:
            raise RuntimeError("ControlTrace already installed")
        self._original_attrs = {
            "set_goal": self.ctrl.__dict__.get("set_goal", _MISSING),
            "format_action": self.gripper.__dict__.get("format_action", _MISSING),
        }
        original_goal = self.ctrl.set_goal
        original_grip = self.gripper.format_action

        def traced_goal(action, *args, **kwargs):
            if self._active:
                self._step["arm_goal_calls"] += 1
                item = _scaled_formula(self.ctrl, action)
            result = original_goal(action, *args, **kwargs)
            if self._active:
                item.update({
                    "eef_pos_at_goal_update": np.array(self.ctrl.ee_pos, copy=True),
                    "eef_orientation_at_goal_update": np.array(self.ctrl.ee_ori_mat, copy=True),
                    "goal_pos_world": np.array(self.ctrl.goal_pos, copy=True),
                    "goal_orientation_world": np.array(self.ctrl.goal_ori, copy=True),
                })
                if self._step["arm_first"] is None:
                    self._step["arm_first"] = _json(item)
            return result

        def traced_grip(action, *args, **kwargs):
            if self._active:
                self._step["gripper_format_calls"] += 1
                item = {"raw_gripper_action": np.array(action, copy=True),
                        "internal_before": np.array(self.gripper.current_action, copy=True)}
            result = original_grip(action, *args, **kwargs)
            if self._active:
                item["formatted_internal_command"] = np.array(result, copy=True)
                item["internal_after"] = np.array(self.gripper.current_action, copy=True)
                item = _json(item)
                if self._step["gripper_first"] is None:
                    self._step["gripper_first"] = item
                self._step["gripper_last"] = item
            return result

        self.ctrl.set_goal = traced_goal
        try:
            self.gripper.format_action = traced_grip
        except BaseException:
            self._restore_attr(self.ctrl, "set_goal", self._original_attrs["set_goal"])
            raise
        self._installed = True
        return self

    def begin_step(self):
        if not self._installed or self._active:
            raise RuntimeError("ControlTrace requires install and no active step")
        rs, robot, ctrl, gripper = _parts(self.single)
        if rs is not self.rs or ctrl is not self.ctrl or gripper is not self.gripper:
            raise RuntimeError("Environment/controller changed; reinstall trace after reset")
        self._step = {"before": _snapshot(self.single), "arm_goal_calls": 0,
                      "gripper_format_calls": 0, "arm_first": None,
                      "gripper_first": None, "gripper_last": None}
        self._active = True
        return copy.deepcopy(self._step["before"])

    def end_step(self):
        if not self._active:
            raise RuntimeError("ControlTrace has no active step")
        try:
            rs, robot, ctrl, gripper = _parts(self.single)
            self._step["after"] = _snapshot(self.single)
            self._step["sim_time_before"] = self._step["before"]["sim_time"]
            self._step["sim_time_after"] = self._step["after"]["sim_time"]
            self._step["delta_sim_time"] = self._step["sim_time_after"] - self._step["sim_time_before"]
            self._step["controller_identity_changed"] = ctrl is not self.ctrl
            self._step["gripper_identity_changed"] = gripper is not self.gripper
            self._step["sim_identity_changed"] = rs.sim is not self.sim
            self._step["gripper_actuator_ctrl_after"] = self._step["after"]["gripper_actuator_ctrl"]
            self._step["gripper_qpos_after"] = self._step["after"]["gripper_qpos"]
            self._step["eef_displacement_world"] = (
                np.asarray(self._step["after"]["eef_pos_world"]) -
                np.asarray(self._step["before"]["eef_pos_world"]))
            return _json(copy.deepcopy(self._step))
        finally:
            self._active = False

    @staticmethod
    def _restore_attr(obj, name, value):
        if value is _MISSING:
            if name in obj.__dict__:
                delattr(obj, name)
        else:
            setattr(obj, name, value)

    def restore(self):
        if not self._installed:
            return
        self._active = False
        self._restore_attr(self.ctrl, "set_goal", self._original_attrs["set_goal"])
        self._restore_attr(self.gripper, "format_action", self._original_attrs["format_action"])
        self._installed = False
