"""Small, bounded diagnostics for real cloud CLI runs."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import torch

def parameter_hash(module, *, frozen=None, exclude_vlm=False):
    digest = hashlib.sha256()
    for name, p in module.named_parameters():
        if frozen is not None and (not p.requires_grad) != frozen:
            continue
        if exclude_vlm and ("vlm" in name.split(".")):
            continue
        x = p.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(x.dtype).encode())
        digest.update(str(tuple(x.shape)).encode())
        digest.update(x.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()

def append_json(path, row):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()

def episode_rows(episodes, *, attempt, episode_start, init_state_id, reset_seed, policy_seed):
    mean = sum(float(e.success) for e in episodes) / len(episodes)
    rows = []
    for i, e in enumerate(episodes):
        rows.append(dict(attempt=attempt, episode_id=episode_start+i,
            init_state_id=init_state_id, reset_seed=reset_seed, policy_seed=policy_seed+i,
            reward=float(e.success), advantage=float(e.success)-mean,
            steps=getattr(e,"steps",None), chunks=len(getattr(e,"chunks",[])),
            initial_observation_digest=getattr(e,"initial_observation_digest",None),
            initial_control_digest=getattr(e,"initial_control_digest",None)))
    return rows

def resource_summary():
    import resource
    row = dict(cpu_rss_hwm_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    if torch.cuda.is_available():
        row.update(torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   torch_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                   cuda_device=torch.cuda.get_device_name())
    return row
