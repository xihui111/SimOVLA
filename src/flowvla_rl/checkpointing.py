"""Update-boundary checkpoints for policy, optimizer, global RNG and progress.

Model construction/loading remains the caller's responsibility. Restoring validates
that the caller already loaded the exact saved model and parameter order. A fresh
simulator begins at the next explicit group reset; mid-episode state is not saved.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import random
from typing import Any
import uuid

import numpy as np
import torch
from safetensors import safe_open
from flowvla_rl.reference import ORIGINAL_SFT_SHA256

SCHEMA_VERSION = 1
MARKER = "checkpoint.json"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reference(path: str | Path, expected_sha256: str) -> dict[str, str]:
    directory = Path(path).expanduser().resolve()
    actual = file_sha256(directory / "model.safetensors")
    if actual != expected_sha256:
        raise ValueError("Fixed original SFT reference SHA256 mismatch")
    return {"checkpoint": str(directory), "sha256": actual}


def _contract(policy: Any, optimizer: torch.optim.Optimizer) -> list[list[dict[str, Any]]]:
    named = {id(p): (name, p) for name, p in policy.named_parameters()}
    expected = {id(p) for p in policy.parameters() if p.requires_grad}
    seen: set[int] = set()
    groups = []
    for group in optimizer.param_groups:
        entries = []
        for parameter in group["params"]:
            identity = id(parameter)
            if identity not in named or not parameter.requires_grad or identity in seen:
                raise ValueError("Optimizer must contain each trainable policy parameter exactly once")
            name, _ = named[identity]
            entries.append({"name": name, "shape": list(parameter.shape),
                            "dtype": str(parameter.dtype)})
            seen.add(identity)
        groups.append(entries)
    if seen != expected:
        raise ValueError("Optimizer does not cover the exact trainable policy parameter set")
    return groups


def _precision(policy: Any, optimizer: torch.optim.Optimizer, precision: str) -> None:
    if precision not in ("legacy", "fp32_trainable"):
        raise ValueError("Unknown precision contract")
    if precision == "fp32_trainable":
        if any(p.requires_grad and p.dtype != torch.float32 for p in policy.parameters()):
            raise ValueError("FP32 checkpoint requires every trainable parameter to be FP32")
        for state in optimizer.state.values():
            if not isinstance(state, dict):
                raise ValueError("AdamW parameter state must be a dictionary")
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in state and (not torch.is_tensor(state[key]) or
                                     state[key].dtype != torch.float32):
                    raise ValueError("FP32 checkpoint requires FP32 optimizer moments")


def _completed_updates(progress: dict[str, Any]) -> int:
    value = progress.get("completed_updates") if isinstance(progress, dict) else None
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
        raise ValueError("progress.completed_updates must be a nonnegative integer")
    return int(value)


def _model_finite(policy: Any) -> None:
    for name, value in policy.state_dict().items():
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError("Cannot checkpoint nonfinite model tensor: " + name)


def _validate_adamw_payload(
    optimizer: torch.optim.Optimizer,
    payload: dict[str, Any],
    progress: dict[str, Any],
    precision: str,
) -> None:
    """Reject missing/corrupt history before optimizer.load_state_dict can mutate it."""
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError("This checkpoint contract supports AdamW only")
    completed = _completed_updates(progress)
    groups, states = payload.get("param_groups"), payload.get("state")
    if not isinstance(groups, list) or not isinstance(states, dict):
        raise ValueError("AdamW state/param_groups structure is invalid")
    if any(not isinstance(i, Integral) or isinstance(i, bool) or i < 0 for i in states):
        raise ValueError("AdamW state identifiers must be nonnegative integers")
    if len(groups) != len(optimizer.param_groups):
        raise ValueError("AdamW saved parameter group count differs")
    matched = []
    identifiers = []
    for saved_group, live_group in zip(groups, optimizer.param_groups, strict=True):
        ids = saved_group.get("params") if isinstance(saved_group, dict) else None
        if not isinstance(ids, list) or len(ids) != len(live_group["params"]):
            raise ValueError("AdamW saved parameter group size differs")
        if any(not isinstance(i, Integral) or isinstance(i, bool) or i < 0 for i in ids):
            raise ValueError("AdamW parameter identifiers must be nonnegative integers")
        identifiers.extend(ids)
        matched.extend((i, p, bool(saved_group.get("amsgrad", False)))
                       for i, p in zip(ids, live_group["params"], strict=True))
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("AdamW parameter identifiers are duplicated")
    if completed == 0:
        if states:
            raise ValueError("Zero-update AdamW checkpoint must have completely empty state")
        return
    if set(states) != set(identifiers):
        raise ValueError("Updated AdamW checkpoint must cover every trainable parameter state")
    for identifier, parameter, amsgrad in matched:
        item = states[identifier]
        required = {"step", "exp_avg", "exp_avg_sq"}
        if amsgrad:
            required.add("max_exp_avg_sq")
        if not isinstance(item, dict) or set(item) != required:
            raise ValueError("Updated AdamW parameter state has missing/unexpected fields")
        step = item["step"]
        if torch.is_tensor(step):
            if (step.ndim != 0 or step.is_complex() or step.dtype == torch.bool or
                    not bool(torch.isfinite(step))):
                raise ValueError("AdamW step must be a finite scalar integer counter")
            step_value = float(step.detach().cpu())
        elif isinstance(step, Real) and not isinstance(step, bool):
            step_value = float(step)
        else:
            raise ValueError("AdamW step must be a finite scalar integer counter")
        if not math.isfinite(step_value) or step_value <= 0 or step_value != math.floor(step_value):
            raise ValueError("Updated AdamW step must be a positive integer")
        for key in required - {"step"}:
            value = item[key]
            if (not torch.is_tensor(value) or value.shape != parameter.shape or
                    not value.is_floating_point()):
                raise ValueError("AdamW moment shape/type differs: " + key)
            expected_dtype = torch.float32 if precision == "fp32_trainable" else parameter.dtype
            if value.dtype != expected_dtype:
                raise ValueError("AdamW moment dtype differs: " + key)
            if not bool(torch.isfinite(value).all()):
                raise ValueError("AdamW moment is nonfinite: " + key)
            if key in ("exp_avg_sq", "max_exp_avg_sq") and bool((value < 0).any()):
                raise ValueError("AdamW second moment must be nonnegative: " + key)


def _capture_rng() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        # Avoid initializing CUDA in CPU-only unit tests or file audits.
        "torch_cuda": [s.cpu().clone() for s in torch.cuda.get_rng_state_all()]
                      if torch.cuda.is_initialized() else None,
    }


def _validate_cuda_rng(rng: dict[str, Any]) -> None:
    saved = rng["torch_cuda"]
    if saved is not None and (not torch.cuda.is_available() or
                              len(saved) != torch.cuda.device_count()):
        raise ValueError("Saved CUDA RNG device count differs from current runtime")


def _restore_rng(rng: dict[str, Any]) -> None:
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"].cpu().to(torch.uint8))
    if rng["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in rng["torch_cuda"]])


def _verify_loaded_model(policy: Any, model_file: Path) -> None:
    state = policy.state_dict()
    with safe_open(model_file, framework="pt", device="cpu") as saved:
        keys = set(saved.keys())
        if not keys.issubset(state):
            raise ValueError("Loaded policy does not match checkpoint tensor keys")
        aliases = saved.metadata() or {}
        for name in set(state) - keys:
            target = aliases.get(name)
            if target not in keys or state[name].data_ptr() != state[target].data_ptr():
                raise ValueError("Loaded policy has missing non-alias checkpoint tensors")
        for name in saved.keys():
            expected, actual = saved.get_tensor(name), state[name].detach().cpu()
            if (actual.shape != expected.shape or actual.dtype != expected.dtype or
                    not torch.equal(actual, expected) or
                    (actual.is_floating_point() and
                     (not bool(torch.isfinite(actual).all()) or
                      not bool(torch.isfinite(expected).all())))):
                raise ValueError("Loaded policy value/dtype differs from checkpoint: " + name)


def _checkpoint_boundary(extra: dict[str, Any]) -> str:
    """Keep legacy metadata without this key; reject unknown declared boundaries."""
    if not isinstance(extra, dict):
        raise ValueError("Invalid checkpoint extra metadata")
    if "resume_boundary" not in extra or extra["resume_boundary"] == "after_optimizer_update_with_empty_pending":
        return "after_update_empty_pending_next_explicit_group_reset"
    if extra["resume_boundary"] == "after_complete_group_with_empty_pending":
        return "after_complete_group_empty_pending_next_explicit_group_reset"
    raise ValueError("Unsupported resume boundary metadata")


def save_training_checkpoint(
    runtime: Any,
    optimizer: torch.optim.Optimizer,
    directory: str | Path,
    *,
    progress: dict[str, Any],
    reference_checkpoint: str | Path,
    precision: str = "fp32_trainable",
    extra: dict[str, Any] | None = None,
    reference_sha256: str = ORIGINAL_SFT_SHA256,
) -> dict[str, Any]:
    """Save at an empty-pending update or explicitly declared complete-group boundary.

    A sibling partial directory is renamed only after all files and the final
    checksum marker are written. Failed partial directories are retained as
    diagnostic evidence; a failed final rename can leave a complete marker in
    an unpublished partial directory. Restoring validates contents, not naming.
    """
    directory = Path(directory).expanduser().resolve()
    if directory.exists():
        raise FileExistsError(f"Checkpoint already exists: {directory}")
    if any(p.grad is not None for p in runtime.policy.parameters()):
        raise ValueError("Checkpoint must be saved after gradients are cleared")
    extra = copy.deepcopy(extra or {})
    boundary = _checkpoint_boundary(extra)
    if extra.get("pending_groups", 0) != 0:
        raise ValueError("Cannot omit pending rollout groups at a checkpoint boundary")
    _model_finite(runtime.policy)
    reference = _reference(reference_checkpoint, reference_sha256)
    contract = _contract(runtime.policy, optimizer)
    _precision(runtime.policy, optimizer, precision)
    optimizer_payload = optimizer.state_dict()
    _validate_adamw_payload(optimizer, optimizer_payload, progress, precision)
    directory.parent.mkdir(parents=True, exist_ok=True)
    partial = directory.with_name(directory.name + ".partial-" + uuid.uuid4().hex)
    partial.mkdir()
    runtime.policy.save_pretrained(partial)
    runtime.preprocessor.save_pretrained(partial)
    runtime.postprocessor.save_pretrained(partial)
    state = {
        "schema_version": SCHEMA_VERSION,
        "optimizer_class": type(optimizer).__module__ + "." + type(optimizer).__qualname__,
        "optimizer": optimizer_payload,
        "parameter_contract": contract,
        "precision": precision,
        "reference": reference,
        "progress": copy.deepcopy(progress),
        "extra": extra,
        "rng": _capture_rng(),
        "boundary": boundary,
        "simulator_state_saved": False,
    }
    torch.save(state, partial / "training_state.pt")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": file_sha256(p)}
             for p in sorted(partial.iterdir()) if p.is_file()}
    marker = {
        "schema_version": SCHEMA_VERSION, "precision": precision,
        "reference": reference, "files": files,
        "boundary": state["boundary"], "simulator_state_saved": False,
    }
    if extra.get("resource_budget") is not None:
        marker["resource_budget"] = copy.deepcopy(extra["resource_budget"])
    (partial / MARKER).write_text(json.dumps(marker, indent=2) + "\n")
    os.replace(partial, directory)
    return {**marker, "progress": copy.deepcopy(progress), "extra": extra}


def restore_training_state(
    optimizer: torch.optim.Optimizer,
    directory: str | Path,
    *,
    policy: Any,
    expected_reference_checkpoint: str | Path,
    expected_precision: str = "fp32_trainable",
    restore_rng: bool = True,
    expected_reference_sha256: str = ORIGINAL_SFT_SHA256,
) -> dict[str, Any]:
    """Validate model/identity/order before restoring optimizer and global RNG.

    The return value keeps progress/extra/RNG metadata, but releases the large CPU
    optimizer payload after loading it to avoid a second retained moments copy.
    """
    directory = Path(directory).expanduser().resolve()
    marker_path = directory / MARKER
    if not marker_path.is_file():
        raise ValueError("Incomplete checkpoint: missing final checkpoint marker")
    marker = json.loads(marker_path.read_text())
    if marker["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported checkpoint schema")
    for name, item in marker["files"].items():
        path = directory / name
        if (path.parent != directory or not path.is_file() or
                path.stat().st_size != item["bytes"] or file_sha256(path) != item["sha256"]):
            raise ValueError("Checkpoint checksum/size mismatch: " + name)
    reference = _reference(expected_reference_checkpoint, expected_reference_sha256)
    state = torch.load(directory / "training_state.pt", map_location="cpu", weights_only=False)
    if state["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported checkpoint state schema")
    if marker.get("resource_budget") != state.get("extra", {}).get("resource_budget"):
        raise ValueError("Checkpoint budget reference differs between marker/state")
    boundary = _checkpoint_boundary(state.get("extra", {}))
    if state.get("boundary") != boundary or marker.get("boundary") != boundary:
        raise ValueError("Checkpoint boundary metadata differs between marker/state/extra")
    if state["precision"] != expected_precision or marker["precision"] != expected_precision:
        raise ValueError("Checkpoint precision contract differs")
    if state["reference"] != reference or marker["reference"] != reference:
        raise ValueError("Checkpoint fixed reference identity differs")
    actual_class = type(optimizer).__module__ + "." + type(optimizer).__qualname__
    if state["optimizer_class"] != actual_class:
        raise ValueError("Checkpoint optimizer class differs")
    if state["parameter_contract"] != _contract(policy, optimizer):
        raise ValueError("Checkpoint trainable parameter names/order/shape/dtype differ")
    _precision(policy, optimizer, expected_precision)
    if restore_rng:
        _validate_cuda_rng(state["rng"])
    _validate_adamw_payload(optimizer, state["optimizer"], state["progress"], expected_precision)
    _verify_loaded_model(policy, directory / "model.safetensors")
    optimizer.load_state_dict(state.pop("optimizer"))
    _validate_adamw_payload(optimizer, optimizer.state_dict(), state["progress"], expected_precision)
    _precision(policy, optimizer, expected_precision)
    if restore_rng:
        _restore_rng(state["rng"])
    state["optimizer_state_restored"] = True
    state["rng_restored"] = bool(restore_rng)
    return state
