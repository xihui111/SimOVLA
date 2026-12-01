#!/usr/bin/env python3
"""Hash cloud evidence and export small logs plus the last two full checkpoints per run."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import tarfile

REQUIRED = {
    "config.json", "model.safetensors", "training_state.pt",
    "policy_preprocessor.json", "policy_postprocessor.json",
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
}

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()

def safe_files(root):
    paths = []
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            if not p.resolve().is_relative_to(root):
                raise ValueError(f"Symlink escapes experiment root: {p}")
            raise ValueError(f"Symlinks are not supported in return evidence; materialize first: {p}")
        if p.is_file():
            paths.append(p)
    return paths

def verify_checkpoint(directory, hashes):
    marker = json.loads((directory/"checkpoint.json").read_text())
    table = marker.get("files")
    if type(marker.get("schema_version")) is not int or marker["schema_version"] != 1 or not isinstance(table, dict) or not REQUIRED.issubset(table):
        raise ValueError(f"Incomplete or unsupported checkpoint marker: {directory}")
    if marker.get("precision") not in ("fp32_trainable", "legacy"):
        raise ValueError(f"Invalid checkpoint precision: {directory}")
    if marker.get("boundary") not in (
        "after_update_empty_pending_next_explicit_group_reset",
        "after_complete_group_empty_pending_next_explicit_group_reset",
    ) or marker.get("simulator_state_saved") is not False:
        raise ValueError(f"Unsupported checkpoint boundary: {directory}")
    for name, expected in table.items():
        if not isinstance(name,str) or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError(f"Unsafe checkpoint filename: {name}")
        path = directory/name
        if not path.is_file() or path.is_symlink() or not isinstance(expected,dict):
            raise ValueError(f"Checkpoint file missing: {path}")
        if type(expected.get("bytes")) is not int or expected["bytes"] != path.stat().st_size:
            raise ValueError(f"Checkpoint size mismatch: {path}")
        actual = hashes.get(path)
        if actual is None:
            actual = hashes[path] = sha256(path)
        if expected.get("sha256") != actual:
            raise ValueError(f"Checkpoint SHA256 mismatch: {path}")
    return marker

def checkpoint_group(directory, root):
    for ancestor in directory.parents:
        if ancestor == root:
            break
        if ancestor.name == "checkpoints":
            return ancestor.parent
    return directory.parent

def update_key(directory):
    updates = [int(m.group(1)) for part in directory.parts
               if (m := re.search(r"update[_-](\d+)",part))]
    groups = [int(m.group(1)) for part in directory.parts
              if (m := re.search(r"group[_-](\d+)",part))]
    return (updates[-1] if updates else -1, groups[-1] if groups else -1,
            directory.as_posix())

def partial_checkpoint(path, root):
    """A marker in a temporary save directory does not publish a checkpoint."""
    for parent in (path, *path.parents):
        if parent == root:
            break
        if parent.name.startswith("pretrained_model.partial-"):
            return parent
    return None

def referenced_file(value, source, root, files, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid {label} path in {source}")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = source.parent/path
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{label} path outside experiment root: {path}")
    if path not in files or not path.is_file():
        raise ValueError(f"Missing {label} file in experiment root: {path}")
    return path

def json_object(path, label):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid {label} JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Invalid {label} JSON object: {path}")
    return value

def verify_interaction_journal(value, source, root, files):
    journal = referenced_file(value, source, root, files, "interaction journal")
    head = referenced_file(str(journal)+".head.json", source, root, files, "interaction head")
    return {journal, head}

def verify_interaction_session(data, source, root, files):
    if not isinstance(data, dict):
        raise ValueError(f"Invalid interaction session: {source}")
    ledger_id = data.get("ledger_id")
    if (type(data.get("schema_version")) is not int or data["schema_version"] != 1
            or not isinstance(ledger_id, str) or not re.fullmatch(r"[0-9a-f]{32}", ledger_id)
            or not isinstance(data.get("root"), str) or not data["root"]):
        raise ValueError(f"Invalid interaction session: {source}")
    base = Path(data["root"]).expanduser()
    if not base.is_absolute():
        base = source.parent/base
    return verify_interaction_journal(str(base/(ledger_id+".jsonl")), source, root, files)

def finite_nonnegative(value):
    if type(value) not in (int, float) or value < 0:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False

def verify_settlement_receipts(state, source, root, files):
    # Older budget files had no segments field; an active segment is not closed.
    segments = state.get("segments", [])
    if not isinstance(segments, list):
        raise ValueError(f"Invalid budget segments: {source}")
    required = set()
    for segment in segments:
        if (not isinstance(segment, dict) or not isinstance(segment.get("token"), str)
                or not segment["token"] or not finite_nonnegative(segment.get("charged_wall_s"))):
            raise ValueError(f"Invalid budget segment: {source}")
        receipt_name = segment.get("settlement_receipt")
        if not isinstance(receipt_name, str) or not Path(receipt_name).is_absolute():
            raise ValueError(f"Invalid budget settlement receipt path: {source}")
        receipt_path = referenced_file(receipt_name, source, root, files, "budget settlement receipt")
        receipt = json_object(receipt_path, "budget settlement receipt")
        try:
            canonical = json.dumps(segment, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid budget segment contents: {source}") from exc
        measured = receipt.get("measured_wall_at_seal_s")
        if (receipt.get("session_id") != state["session_id"]
                or receipt.get("token") != segment["token"]
                or receipt.get("segment_sha256") != hashlib.sha256(canonical).hexdigest()
                or not finite_nonnegative(measured) or measured > segment["charged_wall_s"]):
            raise ValueError(f"Budget settlement receipt mismatch: {receipt_path}")
        required.add(receipt_path)
    return required

def verify_budget_reference(reference, source, root, files):
    if (not isinstance(reference, dict) or type(reference.get("schema_version")) is not int
            or reference["schema_version"] != 1 or not isinstance(reference.get("session_id"), str)
            or not re.fullmatch(r"[0-9a-f]{32}", reference["session_id"])):
        raise ValueError(f"Invalid resource budget reference: {source}")
    state_path = referenced_file(reference.get("session_path"), source, root, files, "budget session")
    head_path = referenced_file(str(state_path)+".head.json", source, root, files, "budget head")
    state = json_object(state_path, "budget session")
    head = json_object(head_path, "budget head")
    minimum_version = reference.get("minimum_version", 0)
    if (type(state.get("schema_version")) is not int or state["schema_version"] != 1
            or state.get("session_id") != reference["session_id"]
            or type(state.get("version")) is not int or state["version"] < 0
            or type(minimum_version) is not int or minimum_version < 0
            or state["version"] < minimum_version
            or not isinstance(state.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", state["sha256"])):
        raise ValueError(f"Invalid budget session identity/state: {state_path}")
    payload = {key: value for key, value in state.items() if key != "sha256"}
    try:
        canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid budget session contents: {state_path}") from exc
    if (hashlib.sha256(canonical).hexdigest() != state["sha256"]
            or type(head.get("version")) is not int or head["version"] != state["version"]
            or head.get("session_id") != reference["session_id"]
            or head.get("sha256") != state["sha256"]):
        raise ValueError(f"Budget session/head integrity mismatch: {state_path}")
    required = {state_path, head_path}
    required.update(verify_settlement_receipts(state, state_path, root, files))
    if state.get("interaction_ledger") is not None:
        required.update(verify_interaction_session(state["interaction_ledger"], state_path, root, files))
    return required

def verify_shared_evidence(root, paths):
    """Reject bundles whose durable-accounting pointers refer outside the bundle."""
    files = set(paths)
    required_evidence = set()
    metadata_names = {"interaction-session.json", "interaction-summary.json", "summary.json",
                      "status.json", "checkpoint.json", "budget-session.json",
                      "budget-interaction-session.json", "budget-ticket.json"}
    for path in paths:
        if path.name not in metadata_names:
            continue
        # Partial checkpoint directories can contain unfinished diagnostic data.
        if path.name == "checkpoint.json" and partial_checkpoint(path.parent, root):
            continue
        try:
            data = json_object(path, path.name)
        except ValueError:
            # Legacy unrelated summary/status files were exported without parsing.
            if path.name in ("summary.json", "status.json"):
                continue
            raise
        if path.name in ("interaction-session.json", "budget-interaction-session.json"):
            required_evidence.update(verify_interaction_session(data, path, root, files))
        if path.name == "interaction-summary.json":
            interaction = data
        elif path.name in ("summary.json", "status.json"):
            interaction = data.get("interaction_accounting")
        else:
            interaction = None
        if interaction is not None:
            if not isinstance(interaction, dict):
                raise ValueError(f"Invalid interaction summary: {path}")
            if interaction.get("enabled") is True or "journal" in interaction:
                required_evidence.update(verify_interaction_journal(interaction.get("journal"), path, root, files))
        if path.name == "budget-session.json":
            required_evidence.update(verify_budget_reference(data, path, root, files))
        if path.name == "budget-ticket.json":
            required_evidence.update(verify_budget_reference(data.get("session"), path, root, files))
            if data.get("expected_interaction") is not None:
                required_evidence.update(verify_interaction_session(data["expected_interaction"], path, root, files))
        if data.get("resource_budget") is not None:
            required_evidence.update(verify_budget_reference(data["resource_budget"], path, root, files))
    return required_evidence

def add_archive(target, files, root):
    with tarfile.open(target, "w:gz", compresslevel=1, dereference=False) as archive:
        for p in sorted(files):
            archive.add(p, arcname=p.relative_to(root).as_posix(), recursive=False)

def export_evidence(root, out):
    root = Path(root).expanduser().resolve()
    out = Path(out).expanduser().resolve()
    if not root.is_dir() or out == root or out.is_relative_to(root):
        raise ValueError("Root must exist; output must be outside the experiment tree")
    out.mkdir(parents=True,exist_ok=False)
    try:
        files = safe_files(root)
        shared_evidence = verify_shared_evidence(root, files)
        hashes = {}
        groups = {}
        complete = []
        partials = {partial for p in files if (partial := partial_checkpoint(p.parent, root))}
        for marker in [p for p in files if p.name == "checkpoint.json"]:
            directory = marker.parent
            if partial_checkpoint(directory, root):
                continue
            verify_checkpoint(directory, hashes)
            complete.append(directory)
            groups.setdefault(checkpoint_group(directory,root),[]).append(directory)
        selected = []
        for candidates in groups.values():
            selected.extend(sorted(candidates,key=update_key)[-2:])
        selected_files = set()
        for directory in selected:
            selected_files.update(p for p in files if p.is_relative_to(directory)
                                  and not partial_checkpoint(p.parent, root))
        incomplete = sorted(partials | {p.parent for p in files if p.name == "model.safetensors"
                             and "checkpoints" in p.relative_to(root).parts
                             and p.parent not in complete and not partial_checkpoint(p.parent, root)})
        for p in files:
            if p not in hashes:
                hashes[p] = sha256(p)
        file_table = {p.relative_to(root).as_posix(): dict(bytes=p.stat().st_size,sha256=hashes[p])
                      for p in files}
        manifest = dict(schema_version=1, root=str(root), file_count=len(files),
                        total_bytes=sum(p.stat().st_size for p in files), files=file_table,
                        checkpoint_selection="last two published complete checkpoints per run by numeric update and group IDs",
                        selected_checkpoints=[p.relative_to(root).as_posix() for p in sorted(selected)],
                        omitted_older_complete_checkpoints=[p.relative_to(root).as_posix() for p in complete if p not in selected],
                        incomplete_checkpoints=[p.relative_to(root).as_posix() for p in incomplete],
                        unpublished_partial_checkpoints=[p.relative_to(root).as_posix() for p in sorted(partials)],
                        referenced_accounting_files=[p.relative_to(root).as_posix() for p in sorted(shared_evidence)],
                        originals_deleted=False, neural_model_or_optimizer_loaded=False)
        small_files = [p for p in files if p in shared_evidence or p.name not in ("model.safetensors","training_state.pt")]
        add_archive(out/"small.tar.gz",small_files,root)
        add_archive(out/"checkpoints.tar.gz",selected_files,root)
        (out/"bundle-manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n")
        targets = [out/n for n in ("small.tar.gz","checkpoints.tar.gz","bundle-manifest.json")]
        (out/"SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in targets))
        (out/"export-status.json").write_text(json.dumps(dict(state="complete",**{k:manifest[k] for k in
            ("selected_checkpoints","incomplete_checkpoints","originals_deleted")}),indent=2)+"\n")
        return manifest
    except BaseException as exc:
        (out/"export-status.json").write_text(json.dumps(dict(state="failed",error=repr(exc),originals_deleted=False),indent=2)+"\n")
        raise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    manifest=export_evidence(args.root,args.out)
    print(json.dumps({k:manifest[k] for k in ("file_count","total_bytes","selected_checkpoints","incomplete_checkpoints")},indent=2))

if __name__ == "__main__":
    main()
