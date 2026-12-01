# Run selected official LeRobot v0.6.0 functions against real checkpoint stats.
# This is a function-level check: no full processor/model/environment is imported.
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from types import MethodType, SimpleNamespace

import torch

STATE = "observation.state"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_selected(path, class_name, names, namespace):
    tree = ast.parse(path.read_text(), filename=str(path))
    body = tree.body if class_name is None else next(
        n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    selected = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in selected} != set(names):
        raise ValueError(f"Missing official function: {path}, {names}")
    module = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        *selected,
    ], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return {n.name: namespace[n.name] for n in selected}


def read_f32_stats(path):
    # Safetensors: uint64 header length, JSON header, then raw tensor bytes.
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError("Truncated safetensors")
    header_len = struct.unpack("<Q", data[:8])[0]
    if header_len > len(data) - 8:
        raise ValueError("Invalid safetensors header length")
    header = json.loads(data[8:8 + header_len])
    base = 8 + header_len
    result = {}
    for key, spec in header.items():
        if not (key.startswith(STATE + ".") or key.startswith("action.")):
            continue
        if spec["dtype"] != "F32":
            raise ValueError(f"This small audit reader supports F32 only: {key}")
        start, end = spec["data_offsets"]
        shape = spec["shape"]
        count = math.prod(shape)
        if not (0 <= start <= end <= len(data) - base and end - start == count * 4):
            raise ValueError(f"Invalid tensor bounds: {key}")
        values = struct.unpack(f"<{count}f", data[base + start:base + end])
        result[key] = torch.tensor(values, dtype=torch.float32).reshape(shape)
    return result


def validate_state_contract(state, stats, max_state_dim, expected_dim=8):
    if state.ndim not in (2, 3):
        raise ValueError(f"Expected [B,D] or [B,T,D], got {list(state.shape)}")
    if state.shape[-1] != expected_dim:
        raise ValueError(f"LIBERO state must keep {expected_dim} dimensions; got {state.shape[-1]}")
    for name in ("mean", "std"):
        if tuple(stats[name].shape) != (expected_dim,):
            raise ValueError(f"Bad {name} shape: {list(stats[name].shape)}")
        if not bool(torch.isfinite(stats[name]).all()):
            raise ValueError(f"Nonfinite {name}")
    if not bool(torch.isfinite(state).all()):
        raise ValueError("Nonfinite state")
    if bool((stats["std"] < 0).any()) or max_state_dim < expected_dim:
        raise ValueError("Invalid standard deviation or insufficient padded width")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, default=Path("local_inputs/reading-assets"))
    parser.add_argument("--output", type=Path, default=Path("outputs/d1-state-audit-20261108"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    upstream = args.output / "upstream"
    manifest = json.loads((args.output / "upstream-manifest.json").read_text())
    for name, spec in manifest["files"].items():
        if sha256(upstream / name) != spec["sha256"]:
            raise ValueError(f"Official source checksum mismatch: {name}")

    assets_expected = {
        "config.json": "5e471c14402a355f8b8784b01f7c144de983a8dd0455dd5126b75fb4b1ca1217",
        "policy_preprocessor.json": "68b0483ad11c0764475002eb49e607109c2d68b0c4108db1ed0a829e2fec0123",
        "policy_preprocessor_step_5_normalizer_processor.safetensors": "a002c0df7f79c5b169c5a899ad151d4ea1bed246c7d82bd93ed1556558d517a9",
    }
    for name, expected in assets_expected.items():
        if sha256(args.assets / name) != expected:
            raise ValueError(f"Checkpoint asset checksum mismatch: {name}")
    cfg = json.loads((args.assets / "config.json").read_text())
    processor = json.loads((args.assets / "policy_preprocessor.json").read_text())
    norm_cfg = next(s["config"] for s in processor["steps"] if s["registry_name"] == "normalizer_processor")
    tensors = read_f32_stats(args.assets / "policy_preprocessor_step_5_normalizer_processor.safetensors")
    stats_cpu = {key: tensors[f"{STATE}.{key}"] for key in ("mean", "std")}
    if tuple(tensors["action.mean"].shape) != (7,):
        raise ValueError("Unexpected action statistics")

    namespace = {"torch": torch, "Tensor": torch.Tensor, "OBS_STATE": STATE,
                 "OBS_IMAGES": "observation.images", "OBS_PREFIX": "observation."}
    # configs/types.py has only standard-library imports and definitions.
    exec(compile((upstream / "src/lerobot/configs/types.py").read_text(),
                 "official-configs-types.py", "exec"), namespace)
    env_fns = load_selected(upstream / "src/lerobot/processor/env_processor.py",
                            "LiberoProcessorStep", ["_process_observation", "_quat2axisangle"], namespace)
    norm_fns = load_selected(upstream / "src/lerobot/processor/normalize_processor.py",
                             "_NormalizationMixin", ["_normalize_observation", "_apply_transform"], namespace)
    load_selected(upstream / "src/lerobot/policies/smolvla/modeling_smolvla.py",
                  None, ["pad_vector"], namespace)
    prepare = load_selected(upstream / "src/lerobot/policies/smolvla/modeling_smolvla.py",
                            "SmolVLAPolicy", ["prepare_state"], namespace)["prepare_state"]
    FeatureType, NormalizationMode, PolicyFeature = (
        namespace[n] for n in ("FeatureType", "NormalizationMode", "PolicyFeature")
    )
    max_dim = cfg["max_state_dim"]
    results = []
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        env = SimpleNamespace()
        for name, fn in env_fns.items():
            setattr(env, name, MethodType(fn, env))
        # Two synthetic observations with known pose/gripper semantics, not actual simulator resets.
        pos = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], device=device)
        quat = torch.tensor([[0, 0, 0, 1], [0, 0, math.sqrt(0.5), math.sqrt(0.5)]],
                            dtype=torch.float32, device=device)
        grip = torch.tensor([[0.02, -0.02], [0.03, -0.03]], device=device)
        image = torch.arange(24, dtype=torch.float32, device=device).reshape(2, 3, 2, 2)
        observation = {"observation.robot_state": {"eef": {"pos": pos, "quat": quat},
                       "gripper": {"qpos": grip}}, "observation.images.camera1": image}
        processed = env._process_observation(observation)
        state = processed[STATE]
        expected = torch.cat((pos, torch.tensor([[0, 0, 0], [0, 0, math.pi / 2]],
                                                device=device), grip), dim=-1)
        torch.testing.assert_close(state, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(processed["observation.images.camera1"],
                                   torch.flip(image, dims=[2, 3]))
        stats = {k: v.to(device) for k, v in stats_cpu.items()}
        validate_state_contract(state, stats, max_dim)
        normalizer = SimpleNamespace(
            features={STATE: PolicyFeature(type=FeatureType.STATE,
                                           shape=tuple(norm_cfg["features"][STATE]["shape"]))},
            normalize_observation_keys=None,
            norm_map={FeatureType.STATE: NormalizationMode.MEAN_STD},
            _tensor_stats={STATE: stats}, eps=norm_cfg["eps"])
        for name, fn in norm_fns.items():
            setattr(normalizer, name, MethodType(fn, normalizer))
        normalized = normalizer._normalize_observation({STATE: state}, inverse=False)[STATE]
        torch.testing.assert_close(normalized, (state - stats["mean"]) / (stats["std"] + norm_cfg["eps"]))
        if not bool(torch.isfinite(normalized).all()):
            raise ValueError("Normalization produced nonfinite values")
        policy = SimpleNamespace(config=SimpleNamespace(max_state_dim=max_dim))
        padded = prepare(policy, {STATE: normalized})
        if tuple(padded.shape) != (2, 32):
            raise ValueError(f"Unexpected padded shape: {padded.shape}")
        torch.testing.assert_close(padded[:, :8], normalized)
        if int(torch.count_nonzero(padded[:, 8:]).item()) != 0:
            raise ValueError("Padding must be zero")
        # B,T,D: only the last observation is passed into the state projection.
        sequence = torch.stack((normalized + 1, normalized), dim=1)
        torch.testing.assert_close(prepare(policy, {STATE: sequence}), padded)
        # A metadata-only shape change 6 -> 8 must not change this numerical path.
        normalizer.features[STATE] = PolicyFeature(type=FeatureType.STATE, shape=(8,))
        normalized_meta8 = normalizer._normalize_observation({STATE: state}, inverse=False)[STATE]
        torch.testing.assert_close(normalized_meta8, normalized, atol=0, rtol=0)

        try:
            normalizer._normalize_observation({STATE: state[:, :6]}, inverse=False)
        except RuntimeError as exc:
            negative_error = str(exc)
            if "6" not in negative_error or "8" not in negative_error:
                raise
        else:
            raise AssertionError("Cropped 6D input must fail against 8D stats")
        guard_rejections = []
        for label, bad in [("cropped6", state[:, :6]),
                           ("nonfinite", torch.full_like(state, float("nan")))]:
            try:
                validate_state_contract(bad, stats, max_dim)
            except ValueError:
                guard_rejections.append(label)
            else:
                raise AssertionError(f"Guard failed to reject {label}")
        result = {"device": device, "passed": True, "input_shape": list(state.shape),
                  "normalized_shape": list(normalized.shape), "padded_shape": list(padded.shape),
                  "gripper_preserved": bool(torch.equal(state[:, 6:8], grip)),
                  "padding_zero_count": int((padded[:, 8:] == 0).sum().item()),
                  "metadata_6_vs_8_identical": True, "last_observation_selected": True,
                  "image_flip_verified": True, "guard_rejections": guard_rejections,
                  "cropped6_error": negative_error,
                  "raw_example": state[0].cpu().tolist(),
                  "normalized_example": normalized[0].cpu().tolist()}
        results.append(result)
        print(f"{device}: PASS state [2,8] -> normalize [2,8] -> pad [2,32]; cropped6 rejected")

    report = {
        "passed": True, "scope": "selected exact official functions, synthetic observations, real checkpoint statistics",
        "full_pipeline_imported": False, "real_libero_reset": False, "full_model_inference": False,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "lerobot_commit": manifest["commit"], "checkpoint_revision": "a120aa9b51f8e55db5ad8284e051963c61a2f5ed",
        "checkpoint_subfolder": "sft-100pct-baseline", "assets_sha256": assets_expected,
        "config_state_declared": cfg["input_features"][STATE]["shape"],
        "processor_state_declared": norm_cfg["features"][STATE]["shape"],
        "stats_state_dim": list(stats_cpu["mean"].shape), "max_state_dim": max_dim,
        "python": sys.version.split()[0], "torch": torch.__version__, "results": results,
        "original_checkpoint_assets_unchanged": all(sha256(args.assets / n) == h for n, h in assets_expected.items()),
    }
    (args.output / "state-audit-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Report:", args.output / "state-audit-report.json")


if __name__ == "__main__":
    main()
