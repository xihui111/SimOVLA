"""LIBERO group rollout collection for nested control/denoising GRPO."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from flowvla_rl.grpo import compute_group_advantages
from flowvla_rl.smolvla_sde import (
    prepare_policy_prefix,
    rollout_autocast,
    sample_sde_chunk,
)
from flowvla_rl.training import StoredChunk, tree_to


CAMERA_MAPPING = {
    "agentview_image": "camera1",
    "robot0_eye_in_hand_image": "camera2",
}
SUITE_MAX_STEPS = {
    "libero_object": 280,
    "libero_spatial": 280,
    "libero_goal": 300,
}


@dataclass
class LiberoRuntime:
    env: Any                      # 当前激活的环境（单任务时就是唯一的那个）
    env_config: Any
    policy: Any
    preprocessor: Any
    postprocessor: Any
    env_preprocessor: Any
    env_postprocessor: Any
    # 多任务训练用：套件内所有任务的环境。headline 报的是**套件级**成功率，
    # 所以一条 RL run 必须在套件的多个任务间轮换，产出**一个**能覆盖整套件的策略；
    # 只在单任务上训出来的策略代表不了套件（那会退化成 10 个各自为政的策略）。
    envs: dict[int, Any] | None = None
    task_id: int = 0
    contract_metadata: dict[str, Any] | None = None

    def select_task(self, task_id: int) -> None:
        """切换到套件内的另一个任务；单任务 runtime 上只允许选它自己。"""
        if self.envs is None:
            if task_id != self.task_id:
                raise ValueError(
                    f"这是单任务 runtime（task {self.task_id}），无法切到 task {task_id}；"
                    "多任务训练请用 make_runtime(..., task_ids=[...]) 构建"
                )
            return
        if task_id not in self.envs:
            raise KeyError(f"task {task_id} 不在本 runtime 的任务集合 {sorted(self.envs)} 中")
        self.env = self.envs[task_id]
        self.task_id = task_id

    @property
    def task_ids(self) -> list[int]:
        return sorted(self.envs) if self.envs else [self.task_id]

    def close(self) -> None:
        if self.envs:
            for env in self.envs.values():
                try:
                    env.close()
                except Exception:  # 关一个失败不应挡住其余的
                    pass
        else:
            self.env.close()


@dataclass(frozen=True)
class EpisodeChunk:
    conditioning_batch: dict[str, Any]
    trajectory: Any
    valid_positions: torch.Tensor


@dataclass(frozen=True)
class EpisodeResult:
    success: bool
    steps: int
    initial_observation_digest: str
    chunks: list[EpisodeChunk]
    # 原始初始观测：仅用于组内**带容差**的同一性比较（见 collect_group）。
    # 哈希无法做容差比较，而 MuJoCo 的 qacc_warmstart 求解器缓存跨 reset 残留，
    # 会在姿态临界稳定的任务上产生 1e-8 量级的 settle 差异 —— 物理上无关紧要，
    # 但会让逐位相等的 digest 断言炸掉（goal/task2、spatial/task4 实测复现）。
    initial_observation: dict[str, Any] = None
    initial_control_state: dict[str, Any] | None = None
    initial_control_digest: str | None = None


def make_runtime(
    checkpoint: str,
    suite: str,
    task_id: int | None = None,
    device: str = "cuda",
    *,
    task_ids: list[int] | None = None,
    local_vlm_path: str | None = None,
    local_files_only: bool = False,
    strict_load: bool = True,
    precision: str = "legacy",
) -> LiberoRuntime:
    """Load the validated v0.6.0 stack and guard the real collector boundary.

    Existing single-task/multi-task calls remain valid. Offline mode requires
    materialized local SFT and VLM configuration/tokenizer directories, because
    upstream nested AutoConfig/AutoProcessor calls do not inherit outer flags.
    Original checkpoint features/statistics are not rewritten.
    precision="legacy" keeps historical audits stable; actual FP32 training
    opts into the same pre-load precision loader used by D4.
    """
    if precision not in ("legacy", "fp32_trainable"):
        raise ValueError("precision must be legacy or fp32_trainable")
    if precision == "fp32_trainable" and not strict_load:
        raise ValueError("FP32 runtime requires strict loading")

    from pathlib import Path

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnv
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor.normalize_processor import NormalizerProcessorStep

    from flowvla_rl.runtime_contract import RuntimeInputContract, validate_state_statistics

    if (task_id is None) == (task_ids is None):
        raise ValueError("task_id 与 task_ids 必须且只能指定一个")
    wanted = [task_id] if task_ids is None else sorted(set(task_ids))
    if not wanted:
        raise ValueError("task_ids 不能为空")
    if local_files_only:
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        if not checkpoint_path.is_dir():
            raise ValueError("local_files_only requires a materialized local SFT directory")
        checkpoint = str(checkpoint_path)
    env_config = LiberoEnv(
        task=suite, task_ids=wanted, camera_name_mapping=CAMERA_MAPPING,
    )
    # Legacy preserves D3's validated numerical route. The FP32 route sets
    # trainable destination precision before strict loading, including resume.
    from flowvla_rl.local_policy import load_local_policy, parameter_precision_report

    if precision == "fp32_trainable":
        if local_vlm_path is None:
            saved_config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
            local_vlm_path = saved_config.vlm_model_name
        bundle = load_local_policy(
            checkpoint, local_vlm_path=local_vlm_path, device=device,
            precision=precision,
        )
        policy = bundle.policy
        policy_config = policy.config
        preprocessor, postprocessor = bundle.preprocessor, bundle.postprocessor
        precision_metadata = dict(bundle.metadata)
    else:
        policy_config = PreTrainedConfig.from_pretrained(
            checkpoint, local_files_only=local_files_only,
        )
        if not isinstance(policy_config, SmolVLAConfig):
            raise TypeError(f"expected a SmolVLA checkpoint, got {type(policy_config).__name__}")
        policy_config.pretrained_path = checkpoint
        policy_config.device = device
        policy_config.empty_cameras = 1
        policy_config.compile_model = False
        # The full SFT file replaces all initial VLM/expert weights. Avoid downloading
        # a second base VLM; strict loading rejects missing SFT parameters.
        policy_config.load_vlm_weights = False
        policy_config.train_expert_only = True
        policy_config.freeze_vision_encoder = True
        # Prefix/state embedding is explicitly evaluated under no_grad during RL.
        policy_config.train_state_proj = False
        tokenizer_override = {}
        if local_vlm_path is not None:
            vlm_path = Path(local_vlm_path).expanduser().resolve()
            if not vlm_path.is_dir() or not (vlm_path / "config.json").is_file():
                raise FileNotFoundError(f"Missing local VLM configuration directory: {vlm_path}")
            policy_config.vlm_model_name = str(vlm_path)
            tokenizer_override = {"tokenizer_processor": {"tokenizer_name": str(vlm_path)}}
        elif local_files_only:
            vlm_path = Path(policy_config.vlm_model_name).expanduser().resolve()
            if not vlm_path.is_dir():
                raise ValueError("Offline runtime requires local_vlm_path for nested VLM/tokenizer loading")
            policy_config.vlm_model_name = str(vlm_path)
            tokenizer_override = {"tokenizer_processor": {"tokenizer_name": str(vlm_path)}}
        policy = SmolVLAPolicy.from_pretrained(
            checkpoint, config=policy_config, local_files_only=local_files_only,
            strict=strict_load,
        )
        policy.eval()
        if any(parameter.requires_grad for parameter in policy.model.state_proj.parameters()):
            raise RuntimeError("The no-grad state prefix projection must be explicitly frozen")
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy_config,
            pretrained_path=checkpoint,
            preprocessor_overrides={
                "device_processor": {"device": device},
                "rename_observations_processor": {"rename_map": {}},
                **tokenizer_override,
            },
        )
        precision_metadata = parameter_precision_report(policy)
    normalizer = next(
        step for step in preprocessor.steps if isinstance(step, NormalizerProcessorStep)
    )
    stats_metadata = validate_state_statistics(normalizer._tensor_stats["observation.state"])
    if policy_config.max_state_dim < 8 or tuple(policy_config.action_feature.shape) != (7,):
        raise ValueError("Expected state capacity >=8 and a seven-dimensional LIBERO action")
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_config, policy_cfg=policy_config,
    )
    built = make_env(env_config, n_envs=1, use_async_envs=False)
    per_task = {t: built[suite][t] for t in wanted}
    active = wanted[0]
    metadata = {
        **stats_metadata,
        "declared_state_shape": list(policy_config.input_features["observation.state"].shape),
        "max_state_dim": policy_config.max_state_dim,
        "action_dim": 7,
        "checkpoint": checkpoint,
        "local_vlm_path": policy_config.vlm_model_name,
        "local_files_only": bool(local_files_only),
        "strict_load": bool(strict_load),
        "load_vlm_weights": False,
        "compile_model": False,
        "train_state_proj": False,
        "train_expert_only": True,
        "freeze_vision_encoder": True,
        "controls_by_task": {},
        "control_checks": 0,
        "observation_checks": 0,
        "dropped_observation_keys": [],
        "precision": precision,
        **precision_metadata,
    }
    runtime = LiberoRuntime(
        env=per_task[active], env_config=env_config, policy=policy,
        preprocessor=preprocessor, postprocessor=postprocessor,
        env_preprocessor=env_preprocessor, env_postprocessor=env_postprocessor,
        envs=per_task if task_ids is not None else None, task_id=active,
        contract_metadata=metadata,
    )
    runtime.env_preprocessor = RuntimeInputContract(
        env_preprocessor, runtime,
        state_stats=lambda: normalizer._tensor_stats["observation.state"],
    )
    return runtime


def _digest_node(node: Any, digest: Any) -> None:
    if isinstance(node, dict):
        for key in sorted(node):
            digest.update(key.encode())
            _digest_node(node[key], digest)
    else:
        array = np.asarray(node)
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())


def _copy_observation(node: Any) -> Any:
    if isinstance(node, dict):
        return {key: _copy_observation(value) for key, value in node.items()}
    return np.array(node, copy=True)


# 组同一性的容差。物理状态的求解器抖动实测在 1e-8 量级，1e-3（弧度/米）已放大
# 十万倍仍远低于任务相关尺度；像素允许少量 LSB 级差异（亚像素位移的渲染量化）。
# 超出容差仍**硬性报错** —— 那说明初始态真的不同，组均值基线不再合法。
_STATE_ATOL = 1e-3
_PIXEL_MAX_DELTA = 3.0        # uint8 LSB
_PIXEL_MAX_FRACTION = 0.02    # 允许 2% 像素有 LSB 级差异


def assert_group_identity(episodes: list["EpisodeResult"]) -> None:
    """带容差的组同一性检验：G 条 episode 的初始观测必须在物理意义上相同。"""
    reference = episodes[0].initial_observation
    for index, episode in enumerate(episodes[1:], start=1):
        problems: list[str] = []

        def compare(a: Any, b: Any, path: str) -> None:
            if isinstance(a, dict) or isinstance(b, dict):
                if not isinstance(a, dict) or not isinstance(b, dict):
                    problems.append(f"{path}: 观测结构不同（dict vs 非 dict）")
                    return
                if a.keys() != b.keys():
                    problems.append(
                        f"{path}: 键不同，缺少 {sorted(a.keys() - b.keys())}，"
                        f"多出 {sorted(b.keys() - a.keys())}"
                    )
                for key in a:
                    if key in b:
                        compare(a[key], b[key], f"{path}.{key}" if path else key)
                return
            x = np.asarray(a, dtype=np.float64)
            y = np.asarray(b, dtype=np.float64)
            if x.shape != y.shape:
                problems.append(f"{path}: 形状 {x.shape} vs {y.shape}")
                return
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                problems.append(f"{path}: 初始观测包含非有限值（NaN/Inf）")
                return
            if x.size == 0:
                return
            delta = np.abs(x - y)
            if "pixel" in path or "image" in path:
                if delta.max() > _PIXEL_MAX_DELTA or (delta > 0).mean() > _PIXEL_MAX_FRACTION:
                    problems.append(
                        f"{path}: 像素 max|Δ|={delta.max():.3g} 差异占比 {(delta > 0).mean():.2%}"
                    )
            elif delta.max() > _STATE_ATOL:
                problems.append(f"{path}: 状态 max|Δ|={delta.max():.3g}")

        compare(reference, episode.initial_observation, "")
        if problems:
            raise AssertionError(
                "GRPO 组内初始观测超出容差（组均值基线不再合法）。"
                f"episode 0 vs {index}:\n  " + "\n  ".join(problems)
            )


def observation_digest(observation: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    _digest_node(observation, digest)
    return digest.hexdigest()


_SIM_CONTROL_FIELDS = ("ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied")


def _capture_control_state(base_env: Any) -> dict[str, np.ndarray]:
    state = {"sim.state": np.array(base_env._env.sim.get_state().flatten(), copy=True)}
    data = base_env._env.sim.data
    for name in _SIM_CONTROL_FIELDS:
        if not hasattr(data, name):
            if name in ("ctrl", "qacc_warmstart"):
                raise AttributeError(f"MuJoCo data lacks required control state: {name}")
            continue
        state[f"sim.{name}"] = np.array(getattr(data, name), copy=True)
    for index, robot in enumerate(base_env._env.robots):
        gripper = getattr(robot, "gripper", None)
        if gripper is not None and hasattr(gripper, "current_action"):
            state[f"robot.{index}.gripper.current_action"] = np.array(
                gripper.current_action, copy=True
            )
    suite_env = base_env._env.env
    for name, observable in getattr(suite_env, "_observables", {}).items():
        state[f"observable.{name}.sampling"] = np.array(
            [observable._time_since_last_sample, observable._current_delay,
             float(observable._sampled)], dtype=np.float64
        )
    for name, value in state.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite initial control state: {name}")
    return state


def capture_control_state(runtime: LiberoRuntime) -> dict[str, np.ndarray]:
    "Return independent flat snapshots of physical and hidden control state."
    if not hasattr(runtime.env, "envs") or len(runtime.env.envs) != 1:
        raise TypeError("control-state capture requires a one-env SyncVectorEnv")
    return _capture_control_state(runtime.env.envs[0].unwrapped)


def _restore_control_state(base_env: Any, snapshot: dict[str, np.ndarray]) -> None:
    data = base_env._env.sim.data
    for name in _SIM_CONTROL_FIELDS:
        key = f"sim.{name}"
        if key not in snapshot:
            continue
        target = getattr(data, name)
        if target.shape != snapshot[key].shape:
            raise RuntimeError(f"Control-state shape changed: {key}")
        target[...] = snapshot[key]
    for index, robot in enumerate(base_env._env.robots):
        key = f"robot.{index}.gripper.current_action"
        if key in snapshot:
            robot.gripper.current_action = np.array(snapshot[key], copy=True)


_SOFT_RESET_PATCHED = False


def _install_soft_reset_patch() -> None:
    """给 lerobot 的 LiberoEnv 装上"软 reset"通道。

    背景（实测定位，见 notes/lab.md E14）：LiberoEnv.reset() 每次都做 robosuite
    **hard reset** —— 重建 MjSim 并由**私有 RandomState** 重采 BDDL 摆放；
    ``seed()`` 控制不了它，``set_init_state`` 只恢复 qpos/qvel、恢复不了
    模型级的 fixture 位置。后果：spatial/goal 的部分任务上，同 init_state_id
    的两次 reset 给出**宏观不同**的场景（实测 14% 像素、max|Δ|≈195），
    GRPO 的组同一性前提被打破（object 全部任务恰好无模型级采样，才一直没炸）。

    软 reset 跳过 robosuite 重建，恢复组首回合 settle 后的物理状态、夹爪命令、
    actuator ctrl、solver warmstart 和外部力输入；不重演 settle。
    走的仍是 gym 的 reset() 接口，TimeLimit/OrderEnforcing 等包装器照常工作；
    官方评测器从不设 ``_flowvla_soft_reset``，行为不受影响。
    """
    global _SOFT_RESET_PATCHED
    if _SOFT_RESET_PATCHED:
        return
    import gymnasium as gym
    from lerobot.envs.libero import LiberoEnv, get_libero_dummy_action

    original_reset = LiberoEnv.reset

    def patched_reset(self, seed=None, **kwargs):
        if not getattr(self, "_flowvla_soft_reset", False):
            return original_reset(self, seed=seed, **kwargs)
        # 快照恢复：把第 1 条 episode settle **完成后**抓下的完整 sim 状态直接
        # set 回去。不重演 settle（重演不可复现：settle 轨迹受控制器目标、
        # 求解器缓存等隐状态影响，实测五种"让重演确定"的尝试全部失败），
        # 不触发 robosuite 场景重采（模型未重建）。
        # set_init_state 本质就是 set_state + forward + 刷新观测，接受任意状态向量。
        gym.Env.reset(self, seed=seed)
        snapshot = getattr(self, "_flowvla_group_snapshot", None)
        control_snapshot = getattr(self, "_flowvla_group_control_snapshot", None)
        if snapshot is None or control_snapshot is None:
            raise RuntimeError("软 reset 需要先有组首条 episode 的物理和控制状态快照")
        # MjSimState 只有 time/qpos/qvel，不含夹爪积分命令或 solver/ctrl 输入。
        _restore_control_state(self, control_snapshot)
        raw_obs = self._env.set_init_state(snapshot)
        # robosuite 的回合簿记也要归零：软路径不走它的 reset，
        # done 标志会残留（下一步直接抛 "executing action in terminated episode"），
        # timestep 会跨 episode 累积、撞上其内部 horizon 后把 done 置 True。
        suite_env = self._env.env
        suite_env.done = False
        suite_env.timestep = 0
        if hasattr(suite_env, "cur_time"):
            suite_env.cur_time = 0
        for robot in self._env.robots:
            controller = robot.controller
            # 控制器缓存的运动学（ee_ori_mat 等）停留在上一条 episode 末尾，
            # 而 eef 观测读的是这份缓存 —— 像素已一致但 eef.mat 差 0.8 就是它。
            # update(force=True) 让缓存从 sim 当前状态重算，再把目标钉到当前位姿。
            if hasattr(controller, "update"):
                try:
                    controller.update(force=True)
                except TypeError:
                    controller.update()
            if hasattr(controller, "reset_goal"):
                controller.reset_goal()
            controller.use_delta = self.control_mode == "relative"
        # 只 force 刷新会累加采样 timer，上一回合相位会污染下一步返回帧。
        # 不改变采样频率：每回合都从相同的 observable phase / 空 cache 开始。
        suite_env._obs_cache = {}
        for observable in getattr(suite_env, "_observables", {}).values():
            observable.reset()
            # 固定 robosuite Observable.reset() 没有清除该标志。
            observable._sampled = False
        # 缓存刷新后重新出观测（set_init_state 里那次 _get_observations 读到的还是旧缓存）
        raw_obs = self._env.env._get_observations(force_update=True) if hasattr(
            self._env, "env") else raw_obs
        # forward 可能覆盖 solver warmstart；最后只恢复控制输入，不动 qpos/qvel。
        _restore_control_state(self, control_snapshot)
        return self._format_raw_obs(raw_obs), {}

    LiberoEnv.reset = patched_reset
    _SOFT_RESET_PATCHED = True


def _reset_to_initial_state(
    runtime: LiberoRuntime, init_state_id: int, seed: int, *, soft: bool = False
):
    """Reset to an explicit init-state index; seed alone is not sufficient.

    ``soft=True`` 用于组内第 2..G 条 episode：跳过 robosuite 场景重建，
    保证与第 1 条完全同场景（GRPO 组均值基线的前提）。
    """
    if not hasattr(runtime.env, "envs") or len(runtime.env.envs) != 1:
        raise TypeError("group collection requires a one-env SyncVectorEnv")
    _install_soft_reset_patch()
    base_env = runtime.env.envs[0].unwrapped
    base_env.init_state_id = init_state_id
    base_env._flowvla_soft_reset = bool(soft)
    observation, info = runtime.env.reset(seed=seed)
    if not soft:
        # 组首条：settle 完成后的完整状态快照，供同组后续 episode 恢复
        base_env._flowvla_group_snapshot = base_env._env.sim.get_state().flatten()
        base_env._flowvla_group_control_snapshot = _capture_control_state(base_env)
        # 观测统一走快照渲染路径：full reset 的 step-渲染与 set_state-渲染有
        # 小幅像素差（实测 max≈47），而组内一致性要求所有 episode 的初始观测
        # 出自同一条渲染管线。物理状态不变（用的就是刚抓的快照），只是重新出观测。
        base_env._flowvla_soft_reset = True
        observation, info = runtime.env.reset(seed=seed)
        # baseline 也记录统一 force 刷新后的 observable 相位；物理/控制输入不变。
        base_env._flowvla_group_control_snapshot = _capture_control_state(base_env)
    # flag **保持 True** 直到下一次显式 full reset：episode 成功结束时
    # SyncVectorEnv 会自动 reset，若走 full 路径会重建模型、重采场景，
    # 让下一条 episode 的快照贴到不同的模型上（组同一性再次被破坏——
    # 手工验证与 collect_group 结果不一致的根因就在这，手工序列没触发过 done）。
    base_env._flowvla_soft_reset = True
    return observation, info


def _success_from_step(reward: Any, terminated: Any, info: dict[str, Any]) -> bool:
    if bool(np.asarray(reward).any()):
        return True
    if "is_success" in info and bool(np.asarray(info["is_success"]).any()):
        return True
    if "final_info" in info:
        final_info = info["final_info"]
        if isinstance(final_info, dict):
            return bool(np.asarray(final_info.get("is_success", False)).any())
        return any(
            isinstance(item, dict) and bool(item.get("is_success", False))
            for item in np.asarray(final_info, dtype=object).reshape(-1)
        )
    return bool(np.asarray(terminated).any()) and bool(np.asarray(reward).any())


def collect_episode(
    runtime: LiberoRuntime,
    *,
    eta: float,
    init_state_id: int,
    reset_seed: int,
    policy_seed: int,
    soft_reset: bool = False,
    max_steps: int | None = None,
    step_observer: Any | None = None,
) -> EpisodeResult:
    """Collect an episode, optionally capped for a bounded local smoke.

    max_steps=None preserves the original suite cap; an explicit cap never
    changes SUITE_MAX_STEPS or other collectors.
    """
    from lerobot.envs import preprocess_observation
    from lerobot.utils.constants import ACTION

    suite_cap = SUITE_MAX_STEPS[runtime.env_config.task]
    if max_steps is None:
        max_steps = suite_cap
    elif isinstance(max_steps, bool) or not isinstance(max_steps, int) or not 1 <= max_steps <= suite_cap:
        raise ValueError(f"max_steps must be an integer in [1,{suite_cap}]")
    runtime.policy.eval()  # optimize_grpo leaves the current policy in train mode.
    torch.manual_seed(policy_seed)
    observation, _ = _reset_to_initial_state(
        runtime, init_state_id, reset_seed, soft=soft_reset
    )
    initial_digest = observation_digest(observation)
    observation_snapshot = _copy_observation(observation)
    control_snapshot = capture_control_state(runtime) if hasattr(runtime.env,"envs") and len(runtime.env.envs)==1 else None
    chunks: list[EpisodeChunk] = []
    total_steps = 0
    success = False
    stopped = False
    action_dim = runtime.policy.config.action_feature.shape[0]

    while total_steps < max_steps and not stopped:
        policy_observation = preprocess_observation(observation)
        policy_observation["task"] = list(runtime.env.call("task_description"))
        policy_observation = runtime.env_preprocessor(policy_observation)
        conditioning = runtime.preprocessor(policy_observation)
        # 与 training.optimize_grpo 的打分共用 rollout_autocast —— 精度必须一致，
        # 否则同一条轨迹算出的 log-prob 不同，ratio 偏离 1，PPO 目标退化成噪声。
        device = next(runtime.policy.parameters()).device
        with torch.no_grad(), rollout_autocast(device):
            prefix_masks, prefix_cache = prepare_policy_prefix(runtime.policy, conditioning)
            trajectory = sample_sde_chunk(
                runtime.policy.model,
                prefix_masks,
                prefix_cache,
                action_dim=action_dim,
                eta=eta,
            )
        normalized_actions = trajectory.actions[:, :, :action_dim]
        actions = runtime.postprocessor(normalized_actions)
        actions = runtime.env_postprocessor({ACTION: actions})[ACTION]
        if tuple(actions.shape) != (1, runtime.policy.config.chunk_size, action_dim) or not bool(torch.isfinite(actions).all()):
            raise RuntimeError("SDE postprocessor produced invalid actions")
        valid_positions = torch.zeros(
            (1, runtime.policy.config.chunk_size), dtype=torch.bool
        )

        execution_horizon = min(
            runtime.policy.config.n_action_steps,
            max_steps - total_steps,
        )
        for position in range(execution_horizon):
            action_numpy = actions[:, position].detach().cpu().numpy()
            if step_observer is not None:
                step_observer.before_step()
            observation, reward, terminated, truncated, info = runtime.env.step(action_numpy)
            if step_observer is not None:
                step_observer.after_step()
            valid_positions[0, position] = True
            total_steps += 1
            success = _success_from_step(reward, terminated, info)
            stopped = success or bool(np.asarray(terminated).any()) or bool(np.asarray(truncated).any())
            if stopped:
                break

        chunks.append(
            EpisodeChunk(
                conditioning_batch=tree_to(conditioning, "cpu"),
                trajectory=trajectory.to("cpu"),
                valid_positions=valid_positions,
            )
        )
    return EpisodeResult(
        success=success,
        steps=total_steps,
        initial_observation_digest=initial_digest,
        chunks=chunks,
        initial_observation=observation_snapshot,
        initial_control_state=control_snapshot,
        initial_control_digest=observation_digest(control_snapshot) if control_snapshot is not None else None,
    )


def collect_group(
    runtime: LiberoRuntime,
    *,
    group_size: int,
    eta: float,
    init_state_id: int,
    reset_seed: int,
    policy_seed: int,
    episode_id_start: int = 0,
    chunk_discount: float = 1.0,
    episode_callback: Callable[[int, EpisodeResult], None] | None = None,
    interaction_observer: Any | None = None,
) -> tuple[list[EpisodeResult], list[StoredChunk]]:
    """Collect a reset-matched group and broadcast its episode advantages.

    ``episode_callback`` receives the zero-based group index and raw result
    immediately after each episode, before collecting the next one.

    ``chunk_discount``（γ≤1）把终局奖励按 reward-to-go 折到各 chunk：
    第 c 个 chunk（共 C 个）的优势 = A · γ^(C-1-c)，越靠近终局 credit 越大。
    默认 1.0 = 原行为（整条 episode 共享同一个标量优势）。
    动机：1-bit 终局奖励摊到 30–60 个动作上，credit assignment 极粗——
    成功 episode 里早期的徘徊动作与临门的关键动作拿到完全相同的正优势，
    梯度里混入了对无关行为的强化。γ<1 是不引入价值函数的最便宜修正。
    """
    if group_size < 2:
        raise ValueError("group_size must be at least two")
    if not 0.0 < chunk_discount <= 1.0:
        raise ValueError("chunk_discount must lie in (0, 1]")
    episodes: list[EpisodeResult] = []
    if interaction_observer is not None:
        interaction_observer.started()
    for index in range(group_size):
        episode_observer = interaction_observer.episode(index) if interaction_observer is not None else None
        episode = collect_episode(
            runtime,
            eta=eta,
            init_state_id=init_state_id,
            reset_seed=reset_seed,
            policy_seed=policy_seed + index,
            # 第 1 条 full reset（初始态分布与评测协议一致），
            # 其余 soft reset（跳过场景重采，保证组内同场景）
            soft_reset=index > 0,
            **({"step_observer": episode_observer} if episode_observer is not None else {}),
        )
        episodes.append(episode)
        if episode_observer is not None:
            episode_observer.completed(episode.steps)
        if episode_callback is not None:
            episode_callback(index, episode)
    if interaction_observer is not None:
        interaction_observer.collected()
    # 哈希相同也可能包含相同的 NaN/Inf；始终核对结构、有限性和原有容差。
    assert_group_identity(episodes)
    baseline_control = episodes[0].initial_control_state
    if baseline_control is not None:
        for ep in episodes:
            state = ep.initial_control_state
            if state is None or state.keys() != baseline_control.keys():
                raise AssertionError("Group hidden control state structure differs")
            for key, x in baseline_control.items():
                y = state[key]
                if np.shape(x) != np.shape(y) or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.allclose(x,y,rtol=0,atol=_STATE_ATOL):
                    raise AssertionError(f"Group hidden control state differs: {key}")
    rewards = torch.tensor(
        [[float(episode.success) for episode in episodes]], dtype=torch.float32
    )
    advantages = compute_group_advantages(rewards)[0]
    stored: list[StoredChunk] = []
    for index, (episode, advantage) in enumerate(
        zip(episodes, advantages.tolist(), strict=True)
    ):
        chunk_count = len(episode.chunks)
        for position, chunk in enumerate(episode.chunks):
            # reward-to-go：终局奖励对第 position 个 chunk 的折扣是 γ^(距终局的 chunk 数)
            credit = chunk_discount ** (chunk_count - 1 - position)
            stored.append(
                StoredChunk(
                    episode_id=episode_id_start + index,
                    conditioning_batch=chunk.conditioning_batch,
                    trajectory=chunk.trajectory,
                    valid_positions=chunk.valid_positions,
                    advantage=float(advantage) * credit,
                )
            )
    return episodes, stored
