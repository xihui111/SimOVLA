"""Offline SmolVLA loading with an explicit parameter-storage precision contract.

This module does not create environments or run forward/backward/optimizer steps.
The FP32 route promotes trainable destinations BEFORE strict safetensors loading,
so future FP32 checkpoints are never rounded through BF16 constructor weights.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LocalPolicyBundle:
    policy: Any
    preprocessor: Any
    postprocessor: Any
    metadata: dict[str, Any]


def _check_precision(precision: str) -> None:
    if precision not in ("legacy", "fp32_trainable"):
        raise ValueError("precision must be 'legacy' or 'fp32_trainable'")


def parameter_precision_report(policy: Any) -> dict[str, Any]:
    """Count unique nn.Parameter objects, including frozen tensors."""
    trainable = Counter()
    frozen = Counter()
    trainable_tensors = frozen_tensors = 0
    for parameter in policy.parameters():
        target = trainable if parameter.requires_grad else frozen
        target[str(parameter.dtype)] += parameter.numel()
        trainable_tensors += int(parameter.requires_grad)
        frozen_tensors += int(not parameter.requires_grad)
    return {
        "trainable_parameters": sum(trainable.values()),
        "frozen_parameters": sum(frozen.values()),
        "trainable_parameter_tensors": trainable_tensors,
        "frozen_parameter_tensors": frozen_tensors,
        "trainable_dtypes": dict(trainable),
        "frozen_dtypes": dict(frozen),
    }


def promote_trainable_parameters(policy: Any) -> dict[str, int]:
    """Preserve Parameter identity/ties and every frozen tensor; call before optimizer creation.

    Existing gradients are rejected rather than silently discarding them. This
    changes storage precision, not the already represented parameter values.
    No optimizer state or historical BF16 rounding is repaired by this operation.
    """
    import torch

    trainable = [p for p in policy.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters to promote")
    if any(p.grad is not None for p in policy.parameters()):
        raise ValueError("Precision promotion must precede gradients and optimizer creation")
    if any(not p.is_floating_point() for p in trainable):
        raise TypeError("Only real floating-point trainable parameters are supported")
    promoted_tensors = promoted_parameters = 0
    with torch.no_grad():
        for parameter in trainable:
            if parameter.dtype != torch.float32:
                # Do not replace nn.Parameter objects: tied names and caller references remain valid.
                parameter.data = parameter.data.to(dtype=torch.float32)
                promoted_tensors += 1
                promoted_parameters += parameter.numel()
    return {"promoted_tensors": promoted_tensors, "promoted_parameters": promoted_parameters}


def load_local_weights(policy: Any, model_file: str | Path, *, precision: str) -> dict[str, Any]:
    """Strictly load a CPU safetensors file into an already constructed model.

    A small dependency boundary permits real safetensors CPU regression tests
    without constructing the full VLA. Legacy preserves constructor dtypes.
    """
    from safetensors.torch import load_model

    _check_precision(precision)
    promotion = {"promoted_tensors": 0, "promoted_parameters": 0}
    if precision == "fp32_trainable":
        promotion = promote_trainable_parameters(policy)
    load_model(policy, str(model_file), strict=True, device="cpu")
    return {"promotion": promotion, **parameter_precision_report(policy)}


def load_local_policy(
    checkpoint: str | Path,
    *,
    local_vlm_path: str | Path,
    device: str = "cuda",
    precision: str = "legacy",
) -> LocalPolicyBundle:
    """Load the policy and its own processors without a LIBERO environment.

    Legacy intentionally uses the exact D3 from_pretrained path. FP32 trainable
    storage uses constructor -> promote -> strict load -> device, not load -> float.
    The caller must keep reference weights anchored to the original SFT.
    """
    _check_precision(precision)
    checkpoint = Path(checkpoint).expanduser().resolve()
    local_vlm_path = Path(local_vlm_path).expanduser().resolve()
    if not checkpoint.is_dir() or not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing materialized checkpoint: {checkpoint}")
    if not local_vlm_path.is_dir() or not (local_vlm_path / "config.json").is_file():
        raise FileNotFoundError(f"Missing local VLM configuration: {local_vlm_path}")

    # Keep heavy optional imports off CPU-only module/test import paths.
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor.normalize_processor import NormalizerProcessorStep
    from flowvla_rl.runtime_contract import validate_state_statistics

    config = PreTrainedConfig.from_pretrained(str(checkpoint), local_files_only=True)
    if not isinstance(config, SmolVLAConfig):
        raise TypeError(f"Expected SmolVLAConfig, got {type(config).__name__}")
    config.pretrained_path = str(checkpoint)
    config.device = device
    config.empty_cameras = 1
    config.compile_model = False
    config.load_vlm_weights = False
    config.train_expert_only = True
    config.freeze_vision_encoder = True
    config.train_state_proj = False
    config.vlm_model_name = str(local_vlm_path)
    if config.max_state_dim < 8 or tuple(config.action_feature.shape) != (7,):
        raise ValueError("Expected state capacity >=8 and a seven-dimensional action")

    promotion = {"promoted_tensors": 0, "promoted_parameters": 0}
    if precision == "legacy":
        policy = SmolVLAPolicy.from_pretrained(
            str(checkpoint), config=config, local_files_only=True, strict=True,
        )
    else:
        policy = SmolVLAPolicy(config)
        weights = load_local_weights(policy, checkpoint / "model.safetensors", precision=precision)
        promotion = weights["promotion"]
        policy.to(device)
    policy.eval()
    if any(p.requires_grad for p in policy.model.vlm_with_expert.vlm.parameters()):
        raise RuntimeError("The shared VLM must remain frozen")
    if any(p.requires_grad for p in policy.model.state_proj.parameters()):
        raise RuntimeError("The no-grad state projection must remain frozen")
    report = parameter_precision_report(policy)
    if report["trainable_parameters"] == 0:
        raise RuntimeError("The internal action expert was accidentally frozen")
    if precision == "fp32_trainable" and report["trainable_dtypes"] != {
        "torch.float32": report["trainable_parameters"]
    }:
        raise RuntimeError("Not all trainable parameters are FP32 after strict loading")

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config, pretrained_path=str(checkpoint),
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": {}},
            "tokenizer_processor": {"tokenizer_name": str(local_vlm_path)},
        },
    )
    normalizers = [step for step in preprocessor.steps if isinstance(step, NormalizerProcessorStep)]
    if len(normalizers) != 1:
        raise ValueError("Expected exactly one state normalizer")
    stats = validate_state_statistics(normalizers[0]._tensor_stats["observation.state"])
    metadata = {
        "checkpoint": str(checkpoint),
        "local_vlm_path": str(local_vlm_path),
        "precision": precision,
        "strict_load": True,
        "local_files_only": True,
        "compile_model": False,
        "load_vlm_weights": False,
        "train_expert_only": True,
        "freeze_vision_encoder": True,
        "train_state_proj": False,
        "declared_state_shape": list(config.input_features["observation.state"].shape),
        "max_state_dim": config.max_state_dim,
        "action_dim": 7,
        "promotion": promotion,
        **stats,
        **report,
    }
    return LocalPolicyBundle(policy, preprocessor, postprocessor, metadata)
