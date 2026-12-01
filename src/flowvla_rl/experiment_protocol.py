"""Frozen initial-state partition for the single-task online experiment."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

def load_manifest(path) -> dict:
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if type(data.get("task_id")) is int and data.get("task_id") == 1:
        expected = {"schema_version": 1, "suite": "libero_object", "task_id": 1, "pool_size": 50,
                    "pilot": list(range(0, 3)), "train": list(range(3, 30)),
                    "monitor": list(range(30, 40)), "test": list(range(40, 50))}
        if (set(data) != set(expected) or
            any(type(data.get(k)) is not int for k in ("schema_version", "task_id", "pool_size")) or
            type(data.get("suite")) is not str or
            any(type(data.get(k)) is not list or any(type(x) is not int for x in data[k])
                for k in ("pilot", "train", "monitor", "test")) or data != expected):
            raise ValueError("Task 1 requires the exact frozen typed initial-state manifest")
    elif data.get("schema_version") != 1 or data.get("suite") != "libero_object" or data.get("task_id") != 0 or data.get("pool_size") != 50:
        raise ValueError("Expected schema 1, libero_object task 0 or exact task 1, pool_size 50")
    seen = set()
    for split in ("pilot", "train", "monitor", "test"):
        ids = data.get(split)
        if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < 50 for i in ids):
            raise ValueError(f"Invalid {split} initial-state IDs")
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("Initial-state splits must be unique and disjoint")
        seen.update(ids)
    if seen != set(range(50)):
        raise ValueError("The four splits must account for all 50 states")
    return {**data, "sha256": hashlib.sha256(raw).hexdigest()}

def training_initial_ids(args) -> list[int]:
    return list(getattr(args, "train_init_ids", range(args.init_state_count)))
