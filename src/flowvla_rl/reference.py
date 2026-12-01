"""Memory-conscious frozen reference construction for SmolVLA KL."""

from __future__ import annotations

import copy

from torch import nn


def make_frozen_reference(model: nn.Module) -> nn.Module:
    """Copy the action expert while sharing the already-frozen VLM.

    SmolVLA's observation prefix cache depends only on the VLM and frozen state
    path, so policy and reference can also consume the same cache. This avoids a
    third policy (old log-probs are cached during rollout) and avoids duplicating
    the ~350M-parameter VLM.
    """
    vlm = model.vlm_with_expert.vlm
    if any(parameter.requires_grad for parameter in vlm.parameters()):
        raise ValueError("the VLM must be frozen before constructing the reference")
    reference = copy.deepcopy(model)
    reference.vlm_with_expert.vlm = vlm
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    reference.eval()
    return reference


def shared_vlm_parameter_count(model: nn.Module, reference: nn.Module) -> int:
    """Assert identity sharing and return the shared VLM parameter count."""
    policy_parameters = list(model.vlm_with_expert.vlm.parameters())
    reference_parameters = list(reference.vlm_with_expert.vlm.parameters())
    if len(policy_parameters) != len(reference_parameters) or any(
        left is not right
        for left, right in zip(policy_parameters, reference_parameters, strict=True)
    ):
        raise AssertionError("policy and reference do not share the same VLM tensors")
    return sum(parameter.numel() for parameter in policy_parameters)



ORIGINAL_SFT_SHA256 = "d5371dfe44e72a8b247e32dd0ae4b6f8129daf54446d897c78c62d7e487c4e40"


def fixed_reference_from_sft(
    policy: nn.Module,
    checkpoint,
    *,
    precision: str = "fp32_trainable",
    expected_sha256: str = ORIGINAL_SFT_SHA256,
) -> nn.Module:
    """Restore reference expert from original SFT, sharing only verified frozen VLM.

    Pass the full policy with policy.model. Its current expert may already be
    RL-updated; copying it alone would incorrectly move the reference. Original
    SFT values are read one CPU tensor at a time and cast to target precision.
    No base VLM or second full policy is instantiated.
    """
    import hashlib
    from pathlib import Path
    import torch
    from safetensors import safe_open

    if precision not in ("legacy", "fp32_trainable"):
        raise ValueError("Unknown reference precision")
    model_file = Path(checkpoint).expanduser().resolve() / "model.safetensors"
    digest = hashlib.sha256()
    with model_file.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected_sha256:
        raise ValueError("Fixed original SFT reference SHA256 mismatch")
    if not hasattr(policy, "model"):
        raise TypeError("Pass the full policy with a .model attribute")
    model = policy.model
    vlm = model.vlm_with_expert.vlm
    if any(p.requires_grad for p in vlm.parameters()):
        raise ValueError("Current VLM must be frozen before sharing")
    if precision == "fp32_trainable" and any(
        p.requires_grad and p.dtype != torch.float32 for p in policy.parameters()
    ):
        raise ValueError("FP32 reference requires FP32 current trainable parameters")
    current = dict(policy.named_parameters())
    with safe_open(model_file, framework="pt", device="cpu") as saved:
        if set(saved.keys()) != set(current):
            raise ValueError("SFT and current policy parameter keys differ")
        for name, p in current.items():
            if not p.requires_grad:
                original = saved.get_tensor(name).to(dtype=p.dtype)
                if original.shape != p.shape or not torch.equal(original, p.detach().cpu()):
                    raise ValueError("Current frozen prefix differs from original SFT: " + name)
        reference = copy.deepcopy(model, memo={id(vlm): vlm})
        with torch.no_grad():
            for name, p in reference.named_parameters():
                if name.startswith("vlm_with_expert.vlm."):
                    continue
                original = saved.get_tensor("model." + name)
                if original.shape != p.shape:
                    raise ValueError("Reference parameter shape differs: " + name)
                p.copy_(original.to(device=p.device, dtype=p.dtype))
    for p in reference.parameters():
        p.requires_grad_(False)
    reference.eval()
    shared_vlm_parameter_count(model, reference)
    return reference
