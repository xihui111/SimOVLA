"""One real SFT action chunk from a saved LIBERO observation; no training."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

# All model/tokenizer paths below are local. Fail if any asset is missing.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies import make_pre_post_processors
from lerobot.processor.normalize_processor import NormalizerProcessorStep
from audit_state_contract import validate_state_contract

WEIGHT_SHA = "d5371dfe44e72a8b247e32dd0ae4b6f8129daf54446d897c78c62d7e487c4e40"
STATE = "observation.state"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def shapes(batch):
    return {k: {"shape": list(v.shape), "dtype": str(v.dtype), "device": str(v.device)}
            for k, v in batch.items() if isinstance(v, torch.Tensor)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--observation", type=Path,
                        default=Path("outputs/d2-local-inference-20261108/policy-observation.pt"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("models/smolvla-libero-sft-a120aa9"))
    parser.add_argument("--vlm-config", type=Path,
                        default=Path("models/SmolVLM2-500M-Video-Instruct-7b375e1"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--load-only", action="store_true", help="Only verify strict full-SFT loading")
    args = parser.parse_args()
    run_id = datetime.now(timezone.utc).strftime("inference-%Y%m%dT%H%M%S%fZ")
    output = args.output or Path("outputs/d2-local-inference-20261108") / run_id
    output.mkdir(parents=True, exist_ok=False)
    report = {"passed": False, "run_id": run_id, "real_libero_observation": False, "scope": "strict_model_load" if args.load_only else "real_observation_action_inference",
              "environment_action_executed": False, "rl_updates": 0,
              "command": [sys.executable, *sys.argv], "device": args.device,
              "seed": args.seed, "output": str(output.resolve())}
    started = time.perf_counter()
    try:
        torch.set_num_threads(4)
        torch.manual_seed(args.seed)
        if args.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            torch.cuda.reset_peak_memory_stats()
        for path in [args.checkpoint / "model.safetensors",
                     args.vlm_config / "config.json"]:
            if not path.is_file():
                raise FileNotFoundError(path)
        weight_sha = sha256(args.checkpoint / "model.safetensors")
        if weight_sha != WEIGHT_SHA:
            raise ValueError("Full SFT checkpoint checksum mismatch")
        report["checkpoint_sha256"] = weight_sha
        report["checkpoint_revision"] = "a120aa9b51f8e55db5ad8284e051963c61a2f5ed"
        report["vlm_config_revision"] = "7b375e1b73b11138ff12fe22c8f2822d8fe03467"
        report["flowvla_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        report["lerobot_commit"] = subprocess.check_output(
            ["git", "-C", "third_party/lerobot", "rev-parse", "HEAD"], text=True).strip()

        cfg = PreTrainedConfig.from_pretrained(str(args.checkpoint), local_files_only=True)
        if not isinstance(cfg, SmolVLAConfig):
            raise TypeError(type(cfg).__name__)
        # Runtime overrides are explicit; original checkpoint files stay unchanged.
        cfg.device = args.device
        cfg.vlm_model_name = str(args.vlm_config.resolve())
        cfg.load_vlm_weights = False
        cfg.empty_cameras = 1
        cfg.compile_model = False
        report["runtime_overrides"] = {
            "device": cfg.device, "vlm_model_name": cfg.vlm_model_name,
            "load_vlm_weights": False, "empty_cameras": 1, "compile_model": False}
        (output / "resolved-config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str) + "\n")
        print("Loading full SFT with strict=True; all model assets are local", flush=True)
        load_started = time.perf_counter()
        policy = SmolVLAPolicy.from_pretrained(
            str(args.checkpoint), config=cfg, local_files_only=True, strict=True)
        policy.eval()
        report["strict_load_passed"] = True
        report["model_load_seconds"] = time.perf_counter() - load_started
        report["parameter_count"] = sum(p.numel() for p in policy.parameters())
        report["parameter_dtypes"] = dict(Counter(str(p.dtype) for p in policy.parameters()))

        if args.load_only:
            report["passed"] = True
            print("PASS strict full SFT load; parameters:", report["parameter_count"], flush=True)
            return
        report["observation_sha256"] = sha256(args.observation)
        capture_path = args.observation.with_name("observation-report.json")
        capture = json.loads(capture_path.read_text())
        if not capture.get("passed") or capture.get("observation_sha256") != sha256(args.observation):
            raise ValueError("Observation provenance does not match a successful capture report")
        report["capture"] = {k: capture.get(k) for k in
                             ("scope", "suite", "task_id", "seed", "requested_init_state_id")}
        report["capture_report_sha256"] = sha256(capture_path)
        observation = torch.load(args.observation, map_location="cpu", weights_only=True)
        expected_keys = {STATE, "observation.images.camera1", "observation.images.camera2", "task"}
        if set(observation) != expected_keys:
            raise ValueError(f"Unexpected policy inputs: {set(observation)}")
        if tuple(observation[STATE].shape) != (1, 8):
            raise ValueError(f"Unexpected real state: {observation[STATE].shape}")
        for key in ("observation.images.camera1", "observation.images.camera2"):
            image = observation[key]
            if image.dtype != torch.float32 or image.ndim != 4 or image.shape[:2] != (1, 3):
                raise ValueError(f"Invalid image format: {key} {image.dtype} {image.shape}")
            if not bool(torch.isfinite(image).all()) or image.min() < 0 or image.max() > 1:
                raise ValueError(f"Image outside finite [0,1]: {key}")
        report["raw_inputs"] = shapes(observation)
        report["task"] = observation["task"]

        report["real_libero_observation"] = True

        pre, post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=str(args.checkpoint),
            preprocessor_overrides={
                "device_processor": {"device": args.device},
                "tokenizer_processor": {"tokenizer_name": str(args.vlm_config.resolve())},
                "rename_observations_processor": {"rename_map": {}},
            })
        normalizer = next(s for s in pre.steps if isinstance(s, NormalizerProcessorStep))
        stats = normalizer._tensor_stats[STATE]
        # Guard is now placed before the actual saved processor and model calls.
        validate_state_contract(observation[STATE], stats, cfg.max_state_dim)
        conditioning = pre(observation)
        expected_normalized = (
            observation[STATE].to(args.device) - stats["mean"].to(args.device)
        ) / (stats["std"].to(args.device) + normalizer.eps)
        torch.testing.assert_close(conditioning[STATE], expected_normalized)
        if tuple(conditioning[STATE].shape) != (1, 8):
            raise ValueError("Real processor changed state width unexpectedly")
        padded = policy.prepare_state(conditioning)
        if tuple(padded.shape) != (1, 32) or int(torch.count_nonzero(padded[:, 8:]).item()) != 0:
            raise ValueError("Invalid real model state padding")
        report["conditioning"] = shapes(conditioning)
        report["normalized_state"] = conditioning[STATE].detach().cpu().tolist()
        report["padded_state_shape"] = list(padded.shape)
        images, masks = policy.prepare_images(conditioning)
        report["prepared_images"] = [list(img.shape) for img in images]
        report["image_masks"] = [mask.cpu().tolist() for mask in masks]
        if report["image_masks"] != [[True], [True], [False]]:
            raise ValueError(f"Unexpected camera masks: {report['image_masks']}")
        del images, masks, padded

        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        noise_cpu = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=generator)
        noise = noise_cpu.to(args.device)
        policy.reset()
        print("Real inputs:", json.dumps(report["conditioning"]), flush=True)
        print("Predicting one ODE chunk; num_steps =", cfg.num_steps, flush=True)
        if args.device == "cuda":
            torch.cuda.synchronize()
        infer_started = time.perf_counter()
        autocast = torch.autocast(device_type=args.device, dtype=torch.bfloat16,
                                  enabled=args.device == "cuda")
        with torch.inference_mode(), autocast:
            normalized_actions = policy.predict_action_chunk(conditioning, noise=noise)
        if args.device == "cuda":
            torch.cuda.synchronize()
        report["inference_seconds"] = time.perf_counter() - infer_started
        actions = post(normalized_actions).detach().cpu()
        if tuple(actions.shape) != (1, 50, 7) or not actions.is_floating_point() or not bool(torch.isfinite(actions).all()):
            raise ValueError(f"Invalid action chunk: {actions.shape}")
        first_action = actions[:, 0, :]
        torch.save({"normalized_actions": normalized_actions.detach().cpu(),
                    "actions": actions, "first_action": first_action,
                    "initial_noise": noise_cpu}, output / "actions.pt")
        report.update({"passed": True, "action_chunk_shape": list(actions.shape),
                       "first_action_shape": list(first_action.shape),
                       "first_action": first_action.tolist(),
                       "all_actions_finite": True, "action_dtype": str(actions.dtype),
                       "max_abs_action": actions.abs().max().item(),
                       "precision": "bf16_autocast" if args.device == "cuda" else "fp32",
                       "python": sys.version.split()[0], "torch": torch.__version__})
        if args.device == "cuda":
            report.update({
                "gpu": torch.cuda.get_device_name(),
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2})
        print("PASS first action:", first_action.tolist(), flush=True)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        if args.device == "cuda" and torch.cuda.is_initialized():
            report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024**2
            report["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024**2
        report["wall_seconds"] = time.perf_counter() - started
        (output / "inference-report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Saved report:", output / "inference-report.json", flush=True)


if __name__ == "__main__":
    main()
