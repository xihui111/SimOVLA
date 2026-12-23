"""Synchronous execution adapter. Import the project's original evaluation runtime."""
import hashlib
import json
import time
from contextlib import contextmanager
from dataclasses import asdict

import numpy as np
import torch
import eval_local_policy as original
from flowvla_rl.libero_rollout import capture_control_state
from lerobot.envs import preprocess_observation
from lerobot.utils.constants import ACTION
from scheduler import Feedback, Prefix, Request, Scheduler, reject_reason


def append(path, row):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")


def feedback(obs):
    robot = obs["robot_state"]
    pos, fingers = robot["eef"]["pos"], robot["gripper"]["qpos"]
    if pos.shape != (1, 3) or fingers.shape != (1, 2) or not np.isfinite(pos).all():
        raise ValueError("missing or invalid synchronized feedback")
    return Feedback(float(pos[0, 2]), float(abs(fingers[0, 0] - fingers[0, 1])))


def diagnose(sim):
    # Evaluation labels only. Never passed to the network or Scheduler.
    i, j = sim.model.get_joint_qpos_addr("alphabet_soup_1_joint0")
    xyz = sim.data.qpos[i:j][:3].tolist()
    contact = False
    for n in range(sim.data.ncon):
        pair = sim.data.contact[n]
        names = [sim.model.geom_id2name(int(k)) or "" for k in (pair.geom1, pair.geom2)]
        if any("alphabet_soup_" in x for x in names) and any(
                "gripper" in x or "finger" in x for x in names):
            contact = True
            break
    return {"contact": contact, "target_xyz": xyz}


@contextmanager
def diagnostic_tap(base):
    # LeRobot can reset internally on success. Sample immediately before that reset.
    env = base._env
    step = env.step
    labels = []

    def record(*args, **kwargs):
        result = step(*args, **kwargs)
        labels.append(diagnose(env.sim))
        return result

    env.step = record
    try:
        yield labels
    finally:
        env.step = step


def predict(rt, obs, generator, device):
    data = preprocess_observation(obs)
    data["task"] = list(rt.env.call("task_description"))
    conditioning = rt.preprocessor(rt.env_preprocessor(data))
    noise = torch.randn((1, 50, 32), dtype=torch.float32, device=device, generator=generator)
    with torch.no_grad(), original.rollout_autocast(device):
        prediction = rt.policy.predict_action_chunk(conditioning, noise=noise)
    if tuple(prediction.shape) != (1, 50, 7) or not bool(torch.isfinite(prediction).all()):
        raise RuntimeError("invalid ODE chunk")
    act = rt.env_postprocessor({ACTION: rt.postprocessor(prediction)})[ACTION]
    actions = act.detach().cpu().numpy()
    if actions.shape != (1, 50, 7) or not np.isfinite(actions).all():
        raise RuntimeError("invalid postprocessed actions")
    return actions, noise


def episode(rt, folder, arm, fixed_h, index, seed, rules, expected=None, *, guard=None):
    if (guard is not None and guard.arm != arm) or (guard is None and arm in ("G","T")):
        raise ValueError("wrong guard for arm")
    started = time.monotonic()
    folder.mkdir()
    rt.policy.eval()
    rt.policy.reset()
    obs, _ = original._reset_to_initial_state(rt, index, seed + index, soft=expected is not None)
    base = rt.env.envs[0].unwrapped
    if base._env.env._check_success() or rt.task_id != 0:
        raise RuntimeError("invalid initial task")
    identity = dict(obs=original.observation_digest(obs),
                    controls=original.observation_digest(capture_control_state(rt)))
    if expected is not None and expected != identity:
        raise RuntimeError(f"reset mismatch {expected} vs {identity}")
    initial = diagnose(base._env.sim)
    append(folder / "initial.json", dict(**identity, **initial, **asdict(feedback(obs))))
    device = next(rt.policy.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed + 100000 + index)
    machine = Scheduler(rules)
    step = plan = 0
    done = success = False
    sent = []
    loop_start = time.monotonic()
    with diagnostic_tap(base) as labels:
        while not done:
            plan += 1
            before = feedback(obs)
            request = Request(rt.task_id, folder.name, plan, step, before)
            t0 = time.monotonic()
            actions, noise = predict(rt, obs, rng, device)
            elapsed = time.monotonic() - t0
            current = Request(rt.task_id, folder.name, plan, step, feedback(obs))
            rejected = reject_reason(request, current, elapsed, rules)
            log = dict(**asdict(request), observation_s=step/20, request_wall_s=t0-loop_start,
                       latency_ms=elapsed*1000, rejected=rejected,
                       noise_sha256=hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest())
            if rejected:
                append(folder / "chunks.jsonl", dict(**log, H=0, M=0, reason=rejected))
                raise RuntimeError(f"plan rejected: {rejected}")
            grip = actions[0, :, 6]
            phase = machine.phase(before, grip)
            phase_h = getattr(rules, phase)
            prefix = guard.start(phase, before, grip) if guard else Prefix.for_arm(arm, fixed_h, phase_h)
            if guard:
                log.update(grip_preview=grip[:guard.rules.long].tolist(),
                           trigger_step=None, trigger_reason=None)
            reason = None
            while not reason:
                k = prefix.sent
                live_phase = machine.phase(before, grip[k:])
                reason = prefix.before_send(getattr(rules, live_phase), done=done)
                if reason:
                    break
                command = actions[:, k].copy()
                obs, reward, term, trunc, info = rt.env.step(command.copy())
                if len(labels) != step + 1:
                    raise RuntimeError("expected one LIBERO step per accepted action")
                step += 1
                sent.append(command)
                success = bool(original._success_from_step(reward, term, info))
                done = success or bool(np.any(term)) or bool(np.any(trunc)) or step == 280
                after = feedback(obs)
                event = machine.accepted(before, float(grip[k]), after)
                reason = prefix.accepted(event, terminal=done)
                if guard:
                    reason, signal = guard.observe(after, prefix.sent, reason)
                    if signal and log["trigger_step"] is None:
                        log.update(trigger_step=step, trigger_reason=signal)
                if done:
                    reason = ("success" if success else "terminated" if np.any(term)
                              else "truncated" if np.any(trunc) else "horizon")
                append(folder / "steps.jsonl", dict(step=step, plan=plan, k=k, phase=live_phase,
                       **asdict(after), event=event, action=command[0].tolist(), **labels[-1]))
                before = after
            append(folder / "chunks.jsonl", dict(**log, phase=phase, H=prefix.planned,
                   cap=prefix.limit, M=prefix.sent, reason=reason, discarded=50-prefix.sent))
    elapsed = time.monotonic()
    actions = np.stack(sent)
    np.save(folder / "executed.npy", actions, allow_pickle=False)
    return dict(arm=arm, index=index, reset_seed=seed+index, policy_seed=seed+100000+index,
                identity=identity, success=success, steps=step, calls=plan, folder=folder.name,
                sim_s=step/20, wall_s=elapsed-loop_start, with_reset_s=elapsed-started,
                action_sha256=hashlib.sha256(actions.tobytes()).hexdigest())


def check_baseline(rt, root, index, seed, row):
    """One independent original fixed-50 run, with an action-byte comparison."""
    original_step = rt.env.step
    sent = []

    def tap(action):
        sent.append(action.copy())
        return original_step(action)

    rt.env.step = tap
    try:
        actual = original.collect_ode_episode(rt, init_state_id=index, reset_seed=seed+index,
                                              policy_seed=seed+100000+index)
    finally:
        rt.env.step = original_step
    digest = hashlib.sha256(np.stack(sent).tobytes()).hexdigest()
    passed = (digest == row["action_sha256"] and actual["success"] == row["success"] and
              actual["initial_observation_digest"] == row["identity"]["obs"] and
              actual["steps"] == row["steps"] and actual["chunks"] == row["calls"])
    append(root / "baseline-check.json", dict(passed=passed, action_sha256=digest, **actual))
    if not passed:
        raise RuntimeError("A differs from original.collect_ode_episode")
