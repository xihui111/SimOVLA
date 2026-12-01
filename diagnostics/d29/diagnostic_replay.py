"""Replay a frozen subset using the original Plan B ODE collector."""
import argparse
from collections import Counter
import hashlib
from importlib import metadata, util
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import sys
import time


KIT = Path(__file__).resolve().parent
PROTOCOL_SHA = "1127edc56e672b0a708b15b649ab66f59570723340b1f5318481c20b5dc82b54"
MODELS = ("SFT", "KL-S29")
TYPES = {(False, False): "both_fail", (True, True): "both_success",
         (True, False): "sft_only", (False, True): "kl_only"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def dump(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha(value):
    return hashlib.sha256(str(value.shape).encode() + str(value.dtype).encode() + value.tobytes()).hexdigest()


def validate_cases():
    require(sha(KIT / "protocol.json") == PROTOCOL_SHA, "unexpected formal protocol SHA")
    protocol = load(KIT / "protocol.json")
    package = load(KIT / "diagnostic_cases.json")
    require(package["schema_version"] == 1 and tuple(package["models"]) == MODELS, "case schema or models")
    require((protocol["sampler"], protocol["renderer"], protocol["precision"],
             protocol["max_steps"], protocol["num_steps"], protocol["chunk_size"]) ==
            ("ode", "osmesa", "fp32_trainable", 280, 10, 50), "formal contract")
    pool_dir = KIT / "assets/new-init-pool-v1"
    require(sha(pool_dir / "new-init-states.npy") == protocol["pool_sha256"], "state pool SHA")
    require(sha(pool_dir / "new-init-manifest.json") == protocol["pool_manifest_sha256"], "pool manifest SHA")
    manifest = load(pool_dir / "new-init-manifest.json")
    scenes = {item["init_state_id"]: item for item in manifest["scenes"]}
    require(package["source"]["protocol_sha256"] == PROTOCOL_SHA, "cases link to a different protocol")
    cases = package["cases"]
    require(len(cases) == 8 and len({c["case_id"] for c in cases}) == 8, "unique case tags")
    require(len({(c["evaluation_seed"], c["init_state_id"]) for c in cases}) == 8, "unique paired case keys")
    require(Counter(c["category"] for c in cases) == {"both_fail": 4, "both_success": 2, "sft_only": 1, "kl_only": 1}, "case categories")
    for case in cases:
        case_id = case["case_id"]
        index, seed = case["init_state_id"], case["evaluation_seed"]
        scene = scenes[index]
        require(re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", case_id) is not None, "unsafe case name")
        require(seed in protocol["seeds"] and case["scene_id"] == scene["scene_id"], f"{case_id}: key mismatch")
        rows = case["episodes"]
        require(set(rows) == set(MODELS) and TYPES[tuple(rows[m]["success"] for m in MODELS)] == case["category"],
                f"{case_id}: outcome category mismatch")
        for model, row in rows.items():
            path = KIT / "actions" / case_id / f"{model}.npy"
            require(sha(path) == row["action_file_sha256"], f"{case_id} {model}: reference array SHA")
            require(row["reset_seed"] == seed + index and row["policy_seed"] == seed + 100000 + index,
                    f"{case_id} {model}: seed mismatch")
            require(all(row[k] == scene[k] for k in ("observation_sha256", "control_sha256")), "frozen scene identity")
            require(1 <= row["steps"] <= 280 and len(row["noise_hashes"]) == row["chunks"] == math.ceil(row["steps"] / 50),
                    f"{case_id} {model}: length")
        a, b = (rows[m]["noise_hashes"] for m in MODELS)
        require(a[:min(len(a),len(b))] == b[:min(len(a),len(b))], f"{case_id}: unpaired noise")
    return protocol, cases


def verify_runtime_assets(project, protocol, model, ckpt, vlm):
    paths = load(KIT / "project-source-sha256.json")
    for relative, expected in paths.items():
        require(sha(project / relative) == expected, f"runtime source mismatch: {relative}")
    frozen = protocol["models"][model]
    for filename, expected in {**frozen["metadata_sha256"],"model.safetensors": frozen["model_sha256"]}.items():
        require(sha(ckpt / filename) == expected, f"{model}: {filename} SHA mismatch")
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        require((vlm / filename).is_file(), f"missing VLM asset: {filename}")
    location = util.find_spec("libero")
    require(location is not None and location.submodule_search_locations, "hf-libero missing")
    libero_root = Path(next(iter(location.submodule_search_locations))) / "libero"
    task_name = "pick_up_the_alphabet_soup_and_place_it_in_the_basket"
    asset_checks = {
        f"bddl_files/libero_object/{task_name}.bddl": "df088984da13131f8332ee0f13a7896c6a97afd02ee5007a42e8fc5e0893571e",
        f"init_files/libero_object/{task_name}.pruned_init": "b9023e5546b239cacb2aaa3c76df3b73c3de6f97500fea5e27a0db9827002a19",
    }
    for relative, expected in asset_checks.items():
        require(sha(libero_root / relative) == expected, f"Task0 asset mismatch: {relative}")
    return {"model": model, "checkpoint": str(ckpt), "model_sha256": frozen["model_sha256"],
            "task_asset_sha256": asset_checks,
            "metadata_sha256": frozen["metadata_sha256"], "project_files": paths,
            "vlm_config_and_tokenizer_sha256": {x: sha(vlm / x) for x in
                    ("config.json", "tokenizer.json", "tokenizer_config.json")}}


def get_versions(torch, device):
    versions = {}
    for name in ("numpy", "torch", "lerobot", "hf-libero", "mujoco", "robosuite", "gymnasium", "pillow"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "platform": platform.platform(), "packages": versions,
            "torch_cuda": torch.version.cuda, "device": device,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "renderer": os.environ.get("MUJOCO_GL"), "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}


def frame_from_observation(obs, step, folder, camera_keys):
    import numpy as np
    from PIL import Image

    for camera in camera_keys:
        image = np.asarray(obs["pixels"][camera])
        if image.ndim == 4 and image.shape[0] == 1:
            image = image[0]
        require(image.ndim == 3 and image.shape[-1] == 3 and image.dtype == np.uint8, f"{camera}: unexpected RGB {image.shape} {image.dtype}")
        Image.fromarray(image).save(folder / f"{step:04d}-{camera}.png")


def physics_snapshot(base, obs):
    import numpy as np

    sim = base._env.sim
    items = {}
    for name in ("alphabet_soup_1_joint0", "basket_1_joint0"):
        i, j = sim.model.get_joint_qpos_addr(name)
        pose = np.asarray(sim.data.qpos[i:j])
        require(pose.shape == (7,) and np.isfinite(pose).all(), f"bad pose: {name}")
        items[name] = pose.tolist()
    contacts = []
    ncon = int(sim.data.ncon)
    for i in range(ncon):
        c = sim.data.contact[i]
        names = [sim.model.geom_id2name(int(idx)) for idx in (c.geom1, c.geom2)]
        if any(any(key in (name or "").lower() for key in ("alphabet_soup","basket","gripper","finger")) for name in names):
            contacts.append({"geom": names, "distance_m": float(c.dist)})
    robot = obs.get("robot_state", {})
    eef = robot.get("eef", {}).get("pos", obs.get("robot0_eef_pos"))
    finger = robot.get("gripper", {}).get("qpos", obs.get("robot0_gripper_qpos"))
    return {"objects_xyz_quat_wxyz": items, "eef_pos": np.asarray(eef).reshape(-1).tolist() if eef is not None else None,
            "gripper_qpos": np.asarray(finger).reshape(-1).tolist() if finger is not None else None,
            "contact_count": ncon, "selected_contacts": contacts}


def first_difference(a, b):
    for n, (left, right) in enumerate(zip(a, b), 1):
        if left != right:
            return n
    return min(len(a),len(b)) + 1 if len(a) != len(b) else None


def replay_case(original, runtime, base, pool, model, case, folder, every, study):
    import numpy as np
    from flowvla_rl.libero_rollout import capture_control_state

    folder.mkdir()
    frames = folder / "frames"
    frames.mkdir()
    index, seed = case["init_state_id"], case["evaluation_seed"]
    ref = case["episodes"][model]
    timing_start = time.perf_counter()
    actions, noise_hashes, steps, reset_calls = [], [], [], []
    sampled_physics = []
    attached_env = saved_inner_step = None
    captured, initial, camera_keys = set(), {}, []
    original_reset = original._reset_to_initial_state
    original_step = runtime.env.step
    original_predict = runtime.policy.predict_action_chunk
    pool.validate_index(index)

    def capture(obs, number):
        frame_from_observation(obs, number, frames, camera_keys)
        captured.add(number)

    def sample_inner_step(*args, **kwargs):
        result = saved_inner_step(*args, **kwargs)
        sampled_physics.append(physics_snapshot(base, result[0]))
        return result

    def checked_reset(rt, init_state_id, seed, *rest, **kwargs):
        nonlocal attached_env, saved_inner_step
        require(rt is runtime and init_state_id == index and seed == ref["reset_seed"]
                and not rest and not kwargs.get("soft", False), "unexpected reset call")
        require(np.array_equal(np.asarray(base._init_states), pool.states), "frozen scene pool changed")
        obs, info = original_reset(rt, init_state_id, seed, *rest, **kwargs)
        initial.update(observation_sha256=original.observation_digest(obs),
                       control_sha256=original.observation_digest(capture_control_state(rt)))
        expected = {k: ref[k] for k in initial}
        matches = all(initial[k] == ref[k] == pool.scenes[index][k] for k in initial)
        dump(folder / "reset-identity.json", {"expected":expected,"observed":initial,"matches":matches,
                                              "environment_study":study})
        require(matches or study, "initial scene hash mismatch; see reset-identity.json")
        require(not base._env.env._check_success(), "initial scene already successful")
        reset_calls.append(index)
        original_keys = set(obs["pixels"])
        require(original_keys == {"camera1","camera2"}, f"unexpected cameras: {original_keys}")
        camera_keys.extend(sorted(original_keys))
        steps.append({"step":0, **physics_snapshot(base, obs)})
        capture(obs, 0)
        # The LeRobot wrapper can reset after a successful return from its
        # inner LIBERO step. Read simulator state before that reset happens.
        attached_env = base._env
        saved_inner_step = attached_env.step
        attached_env.step = sample_inner_step
        return obs, info

    def traced_predict(*args, **kwargs):
        noise = kwargs["noise"].detach().cpu().numpy()
        require(noise.shape == (1,50,32) and np.isfinite(noise).all(), "wrong noise shape or value")
        noise_hashes.append(array_sha(noise))
        return original_predict(*args, **kwargs)

    def traced_step(action, *args, **kwargs):
        recorded = np.array(action, copy=True)
        require(recorded.shape == (1,7) and np.isfinite(recorded).all(), "invalid action")
        result = original_step(action, *args, **kwargs)
        obs, reward, terminated, truncated, info = result
        actions.append(recorded)
        number = len(actions)
        successful = bool(original._success_from_step(reward, terminated, info))
        ended = bool(np.asarray(terminated).any())
        timed = bool(np.asarray(truncated).any())
        same_step_autoreset = any(k in info for k in ("final_obs", "final_observation"))
        require(len(sampled_physics) == number, "expected exactly one inner LIBERO step per control command")
        steps.append({"step": number, "task_success_from_step": successful, "terminated": ended,
                      "truncated": timed, "same_step_autoreset": same_step_autoreset,
                      "reward": np.asarray(reward).reshape(-1).tolist(),
                      "sim_snapshot_phase": "before_lerobot_terminal_reset",
                      **sampled_physics[-1]})
        if not same_step_autoreset and (number % every == 0 or successful or ended or timed or number == 280):
            capture(obs, number)
        return result

    original._reset_to_initial_state = checked_reset
    runtime.policy.predict_action_chunk = traced_predict
    runtime.env.step = traced_step
    try:
        result = original.collect_ode_episode(runtime, init_state_id=index, reset_seed=ref["reset_seed"],
                                             policy_seed=ref["policy_seed"])
    finally:
        original._reset_to_initial_state = original_reset
        runtime.policy.predict_action_chunk = original_predict
        runtime.env.step = original_step
    n = result["steps"]
    require(reset_calls == [index] and 1 <= n == len(actions) <= 280, "incomplete episode")
    require(result["initial_observation_digest"] == initial["observation_sha256"], "collector initial digest")
    require(result["chunks"] == len(noise_hashes) == math.ceil(n / 50), "unexpected chunk count")
    require(bool(result["success"]) == steps[-1]["task_success_from_step"], "terminal success differs")
    arrays = np.stack(actions)
    np.save(folder / "actions.npy", arrays, allow_pickle=False)
    action_hash = array_sha(arrays)
    with (folder / "telemetry.jsonl").open("w", encoding="utf-8") as stream:
        for record in steps:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    observed = {"success": bool(result["success"]), "steps": n, "chunks": result["chunks"], **initial,
                "reset_seed": ref["reset_seed"], "policy_seed": ref["policy_seed"], "noise_hashes": noise_hashes,
                "action_trace_sha256": action_hash, "action_file_sha256": sha(folder / "actions.npy")}
    comparisons = {k: observed[k] == ref[k] for k in observed}
    comparisons["first_noise_difference_chunk"] = first_difference(noise_hashes, ref["noise_hashes"])
    comparisons["exact_replay"] = all(comparisons[k] for k in observed if k != "action_file_sha256")
    comparison = {"case_id": case["case_id"], "scene_id": case["scene_id"], "model": model,
                  "evaluation_seed": seed, "category": case["category"], "observed": observed,
                  "archive_expected": ref, "match": comparisons, "frame_steps": sorted(captured),
                  "cameras": camera_keys, "seconds": time.perf_counter() - timing_start}
    dump(folder / "episode.json", comparison)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check-kit", "preflight", "replay"))
    parser.add_argument("--project", type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--vlm", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--case", action="append")
    parser.add_argument("--capture-every", type=int, default=5)
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    parser.add_argument("--environment-study", action="store_true", help="Local recorder check. Allows different initial fingerprints and does not count as formal reproduction.")
    args = parser.parse_args()
    protocol, cases = validate_cases()
    if args.mode == "check-kit":
        print("KIT_OK: 8 frozen pairs with matching observation, control and noise prefixes")
        return
    for k in ("project", "model", "vlm"):
        require(getattr(args,k) is not None, f"--{k} is required")
    project, vlm = args.project.resolve(), args.vlm.resolve()
    ckpt = (args.checkpoint or Path(protocol["models"][args.model]["checkpoint"])).resolve()
    identity = verify_runtime_assets(project, protocol, args.model, ckpt, vlm)
    if args.mode == "preflight":
        print(json.dumps(identity, indent=2))
        return

    require(args.out is not None and args.capture_every >= 1, "--out and positive --capture-every required")
    require(os.environ.get("MUJOCO_GL") == "osmesa" and os.environ.get("PYOPENGL_PLATFORM") == "osmesa", "OSMesa environment required")
    tags = set(args.case or [x["case_id"] for x in cases])
    selected = [c for c in cases if c["case_id"] in tags]
    require(len(selected) == len(tags) and tags, "--case must name a frozen case")
    sys.path[:0] = [str(project / "src"), str(project / "scripts"), str(KIT / "tools")]
    import numpy as np
    import torch
    import eval_local_policy as original
    from capture_libero_observation import prepare_libero_config
    from plan_b_pool import FrozenScenePool

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    records = []
    runtime = None
    try:
        dump(out / "config.json", {"identity": identity, "protocol_sha256": PROTOCOL_SHA,
             "case_manifest_sha256": sha(KIT / "diagnostic_cases.json"), "cases": [c["case_id"] for c in selected],
             "capture_every": args.capture_every, "environment_study":args.environment_study,
             "environment": get_versions(torch, args.device)})
        dump(out / "status.json", {"state":"running","completed":0})
        seed = selected[0]["evaluation_seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        prepare_libero_config()
        runtime = original.make_runtime(str(ckpt), "libero_object", task_id=0, device=args.device,
                                        local_vlm_path=str(vlm), local_files_only=True, precision="fp32_trainable")
        original.assert_eval_contract(runtime)
        baseline = load(KIT / f"runtime-{args.model.lower()}.json")
        for key in ("declared_state_shape", "max_state_dim", "action_dim", "local_files_only", "strict_load",
                    "load_vlm_weights", "compile_model", "train_state_proj", "train_expert_only",
                    "freeze_vision_encoder", "precision"):
            require(runtime.contract_metadata[key] == baseline[key], "static runtime contract: " + key)
        require(runtime.task_id == 0, "expected task 0")
        dump(out / "runtime-start.json", runtime.contract_metadata)
        pool = FrozenScenePool(KIT)
        base = pool.install(runtime)
        for case in selected:
            record = replay_case(original, runtime, base, pool, args.model, case, out / case["case_id"], args.capture_every, args.environment_study)
            records.append(record)
            print(f"{args.model} {record['case_id']} exact={record['match']['exact_replay']} steps={record['observed']['steps']}", flush=True)
            dump(out / "status.json", {"state":"running","completed":len(records)})
        dump(out / "runtime-final.json", runtime.contract_metadata)
        runtime.close()
        runtime = None
        dump(out / "summary.json", {"completed": len(records), "exact": sum(x["match"]["exact_replay"] for x in records),
                                     "cases": [{"id": x["case_id"], "match": x["match"]} for x in records]})
        dump(out / "status.json", {"state":"complete","completed":len(records)})
    except BaseException as exc:
        dump(out / "status.json", {"state":"failed","completed":len(records),"error":repr(exc)})
        raise
    finally:
        if runtime is not None:
            runtime.close()


if __name__ == "__main__":
    main()
