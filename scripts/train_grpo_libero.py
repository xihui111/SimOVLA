#!/usr/bin/env python
"""Bounded online SmolVLA GRPO with explicit FP32 loading and fixed-SFT resume."""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from flowvla_rl.checkpointing import save_training_checkpoint, restore_training_state
from flowvla_rl.libero_rollout import collect_group, make_runtime
from flowvla_rl.reference import fixed_reference_from_sft
from flowvla_rl.run_logging import RunLedger
from flowvla_rl.interaction_accounting import InteractionLedger
from resource_budget import BudgetGuard
from flowvla_rl.training import optimize_grpo
from flowvla_rl.experiment_protocol import load_manifest, training_initial_ids
from flowvla_rl.cloud_audit import parameter_hash, append_json, episode_rows, resource_summary


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="models/smolvla-libero-sft-a120aa9",
                        help="Initial current model; --resume overrides it with saved model weights")
    parser.add_argument("--reference-checkpoint", required=True,
                        help="Materialized ORIGINAL SFT checkpoint, never the updated resume model")
    parser.add_argument("--precision", choices=("legacy", "fp32_trainable"), default="fp32_trainable")
    parser.add_argument("--vlm-config", default=None, help="Fixed local VLM configuration/tokenizer directory")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--suite", default="libero_object")
    parser.add_argument("--task-ids", default="0", help="Comma-separated tasks; default remains one local pilot task")
    parser.add_argument("--resume", default="", help="Complete new-schema checkpoint directory (model + optimizer/RNG/progress)")
    parser.add_argument("--group-size", type=int, default=4)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--groups", type=int, default=1, help="Target TOTAL completed updates, including resumed updates")
    target.add_argument("--sampling-groups", type=int, default=None,
                        help="Normally finish after TOTAL complete sampling groups, including collapsed/resumed groups; requires groups-per-update=1")
    parser.add_argument("--groups-per-update", type=int, default=1)
    parser.add_argument("--chunk-discount", type=float, default=1.0)
    parser.add_argument("--collapse-window", type=int, default=50)
    parser.add_argument("--max-collapse-rate", type=float, default=0.97)
    parser.add_argument("--max-attempts", type=int, default=3,
                        help="Target TOTAL attempts including resumed groups; 0 requests the mode-specific automatic bound")
    parser.add_argument("--eta", type=float, default=0.4)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--init-state-manifest", default=None, help="Frozen disjoint pilot/train/monitor/test IDs; training uses only train")
    parser.add_argument("--save-first-mixed", action="store_true", help="Store one CPU trajectory group for local acceptance")
    parser.add_argument("--init-state-count", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--run-root", default=os.environ.get("FLOWVLA_RUNS", "results/runs"))
    parser.add_argument("--interaction-root", default=None,
                        help="Append durable physical interaction records here; tracked resume continues the saved ledger even if omitted")
    parser.add_argument("--interaction-session", default=None,
                        help="Continue physical counts from a prior session JSON when restarting from original SFT without --resume")
    args = parser.parse_args(argv)
    if min(args.group_size, args.groups, args.groups_per_update, args.collapse_window,
           args.epochs, args.init_state_count, args.save_every) <= 0 or args.group_size < 2:
        parser.error("group-size>=2 and groups/groups-per-update/window/epochs/init-count/save-every must be positive")
    if min(args.eta, args.lr, args.max_grad_norm) <= 0 or args.clip_epsilon < 0 or args.kl_beta < 0:
        parser.error("eta/lr/max-grad-norm must be positive; clip/KL must be nonnegative")
    if args.max_attempts < 0 or not 0 < args.max_collapse_rate <= 1 or not 0 < args.chunk_discount <= 1:
        parser.error("invalid attempt bound, collapse rate or chunk discount")
    if args.sampling_groups is not None:
        if args.sampling_groups <= 0:
            parser.error("--sampling-groups must be positive")
        if args.groups_per_update != 1:
            parser.error("--sampling-groups requires --groups-per-update 1; pending groups cannot be discarded")
        if args.max_attempts and args.max_attempts < args.sampling_groups:
            parser.error("--max-attempts must cover --sampling-groups (or be 0 for the automatic bound)")
    try:
        args.task_id_list = sorted({int(t) for t in args.task_ids.split(",") if t.strip()})
    except ValueError:
        parser.error("--task-ids must contain comma-separated integers")
    if not args.task_id_list or min(args.task_id_list) < 0:
        parser.error("--task-ids must contain nonnegative task IDs")
    if args.init_state_manifest:
        manifest = load_manifest(args.init_state_manifest)
        if args.suite != manifest["suite"] or args.task_id_list != [manifest["task_id"]] or args.init_state_count != manifest["pool_size"]:
            parser.error("Manifest requires libero_object task 0 and pool size 50")
        args.init_state_manifest = str(Path(args.init_state_manifest).expanduser().resolve())
        args.init_manifest_sha256 = manifest["sha256"]
        args.train_init_ids = manifest["train"]
    args.current_checkpoint = str(Path(args.resume or args.checkpoint).expanduser().resolve())
    args.reference_checkpoint = str(Path(args.reference_checkpoint).expanduser().resolve())
    if args.precision == "fp32_trainable":
        if not args.vlm_config:
            parser.error("FP32 training requires --vlm-config with the fixed materialized local assets")
        if not (Path(args.current_checkpoint) / "model.safetensors").is_file():
            parser.error("FP32 training requires a materialized current checkpoint directory")
        args.local_files_only = True
    if not (Path(args.reference_checkpoint) / "model.safetensors").is_file():
        parser.error("--reference-checkpoint must be the materialized original SFT directory")
    if args.resume and not (Path(args.current_checkpoint) / "checkpoint.json").is_file():
        parser.error("--resume requires a complete new-schema checkpoint.json; legacy weights are a warm start, not exact resume")
    if args.interaction_session:
        if args.resume or args.current_checkpoint != args.reference_checkpoint:
            parser.error("--interaction-session is only for original-SFT restart without --resume")
        if not Path(args.interaction_session).expanduser().is_file():
            parser.error("--interaction-session requires the prior interaction-session.json")
    return args


def make_training_contract(args) -> dict:
    """Keep legacy update contracts; freeze the new fixed-group mode and total N."""
    fields = ("suite", "group_size", "groups_per_update", "chunk_discount", "eta", "lr",
              "clip_epsilon", "kl_beta", "epochs", "max_grad_norm", "seed",
              "init_state_count", "collapse_window", "max_collapse_rate", "precision")
    contract = {**{name: getattr(args, name) for name in fields},
            "task_id_list": list(args.task_id_list),
            "vlm_config": str(Path(args.vlm_config).expanduser().resolve()) if args.vlm_config else None}
    if getattr(args, "init_state_manifest", None):
        contract.update(init_manifest_sha256=args.init_manifest_sha256,
                        train_init_ids=list(args.train_init_ids))
    if getattr(args, "sampling_groups", None) is not None:
        contract.update(stopping_mode="complete_sampling_groups_v1", sampling_groups=args.sampling_groups)
    return contract


def make_optimizer(policy, *, lr, precision):
    trainable = [p for p in policy.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable VLA parameters")
    if precision == "fp32_trainable" and any(p.dtype != torch.float32 for p in trainable):
        raise ValueError("Actual runtime has non-FP32 trainable parameters")
    return torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-10, foreach=False)


def assert_optimizer_precision(policy, optimizer, precision):
    if precision != "fp32_trainable":
        return
    for parameter in policy.parameters():
        if not parameter.requires_grad:
            continue
        if parameter.dtype != torch.float32:
            raise ValueError("Trainable parameter lost FP32 storage")
        for name in ("exp_avg", "exp_avg_sq"):
            value = optimizer.state.get(parameter, {}).get(name)
            if value is not None and value.dtype != torch.float32:
                raise ValueError("AdamW moment lost FP32 storage")


def restore_progress(saved, args):
    extra = saved.get("extra", {})
    if extra.get("training_contract") != make_training_contract(args):
        raise ValueError("Resume training contract differs; changing a sampler/optimizer setting is not exact resume")
    sampling_target = getattr(args, "sampling_groups", None)
    boundary = ("after_complete_group_with_empty_pending" if sampling_target is not None
                else "after_optimizer_update_with_empty_pending")
    if extra.get("pending_groups") != 0 or extra.get("resume_boundary") != boundary:
        raise ValueError("Resume checkpoint is not a complete empty-pending boundary")
    progress = saved["progress"]
    for name in ("attempted_groups", "completed_updates", "episodes", "collapsed_groups"):
        value = progress.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("Invalid saved progress: " + name)
    window = progress.get("collapse_window")
    if not isinstance(window, list) or len(window) > args.collapse_window or any(x not in (0, 1) for x in window):
        raise ValueError("Invalid saved collapse window")
    if progress["episodes"] != progress["attempted_groups"] * args.group_size:
        raise ValueError("Resume episode count must equal attempted_groups * group_size")
    if progress["collapsed_groups"] > progress["attempted_groups"]:
        raise ValueError("Resume collapsed_groups exceeds attempted_groups")
    mixed_groups = progress["attempted_groups"] - progress["collapsed_groups"]
    if progress["completed_updates"] * args.groups_per_update > mixed_groups:
        raise ValueError("Resume completed updates exceed the available mixed groups")
    if sampling_target is not None and progress["completed_updates"] != mixed_groups:
        raise ValueError("Fixed-group resume requires every mixed group to have completed one update")
    if sampling_target is not None and progress["attempted_groups"] > sampling_target:
        raise ValueError("--sampling-groups target is lower than restored attempted groups")
    if sampling_target is None and progress["completed_updates"] > args.groups:
        raise ValueError("--groups target is lower than restored completed updates")
    return progress


def main() -> None:
    args = parse_args()
    budget_guard = BudgetGuard.from_environment()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ledger = RunLedger(args.run_root,
                       f"grpo_{args.suite}_tasks{len(args.task_id_list)}_seed{args.seed}",
                       vars(args), project_dir=Path(__file__).parents[1])
    runtime = None
    interaction = None
    saved_interaction = None
    restored_progress = None
    saved_budget = None
    started = time.perf_counter()
    try:
        runtime = make_runtime(
            args.current_checkpoint, args.suite, task_ids=args.task_id_list,
            local_vlm_path=args.vlm_config, local_files_only=args.local_files_only,
            precision=args.precision,
        )
        reference = fixed_reference_from_sft(
            runtime.policy, args.reference_checkpoint, precision=args.precision)
        frozen_hash = parameter_hash(runtime.policy, frozen=True)
        reference_hash = parameter_hash(reference, exclude_vlm=True)
        initial_trainable_hash = parameter_hash(runtime.policy, frozen=False)
        audit_initial = dict(frozen_sha256=frozen_hash, reference_non_vlm_sha256=reference_hash,
                             trainable_sha256=initial_trainable_hash,
                             runtime_contract=getattr(runtime,"contract_metadata",None),
                             manifest_sha256=getattr(args,"init_manifest_sha256",None))
        (ledger.path/"audit-initial.json").write_text(json.dumps(audit_initial, indent=2)+"\n")
        if args.init_state_manifest:
            (ledger.path/"init-states.json").write_bytes(Path(args.init_state_manifest).read_bytes())
        optimizer = make_optimizer(runtime.policy, lr=args.lr, precision=args.precision)
        completed = attempted = collapsed = total_episodes = 0
        window = deque(maxlen=args.collapse_window)
        last_checkpoint = Path(args.current_checkpoint) if args.resume else None

        # Construct current, fixed SFT reference and optimizer before restoring RNG.
        # No environment is resumed mid-episode: the next explicit group reset is the boundary.
        if args.resume:
            saved = restore_training_state(
                optimizer, args.current_checkpoint, policy=runtime.policy,
                expected_reference_checkpoint=args.reference_checkpoint,
                expected_precision=args.precision, restore_rng=True,
            )
            progress = restore_progress(saved, args)
            restored_progress = dict(progress)
            saved_interaction = saved.get("extra", {}).get("interaction_accounting")
            saved_budget = saved.get("extra", {}).get("resource_budget")
            attempted = progress["attempted_groups"]
            completed = progress["completed_updates"]
            total_episodes = progress["episodes"]
            collapsed = progress["collapsed_groups"]
            window.extend(progress["collapse_window"])
            del saved
            print(f"[resume] loaded CURRENT weights from {args.current_checkpoint}; "
                  f"fixed SFT reference remains {args.reference_checkpoint}; "
                  f"saved boundary={completed} updates/{attempted} groups/{total_episodes} episodes; "
                  "next group uses the saved counter, not group zero", flush=True)
        assert_optimizer_precision(runtime.policy, optimizer, args.precision)
        sampling_target = args.sampling_groups
        attempt_cap = args.max_attempts or (sampling_target if sampling_target is not None
                                          else max(args.groups * args.groups_per_update * 40, 400))
        pending_chunks = []
        pending_groups = 0
        pending_successes = []
        contract = make_training_contract(args)
        if args.interaction_session:
            saved_interaction = json.loads(Path(args.interaction_session).expanduser().read_text())
            if not isinstance(saved_interaction, dict) or not saved_interaction:
                raise ValueError("Invalid interaction session metadata")
            saved_budget = saved_interaction.get("resource_budget")
        if saved_budget is not None and budget_guard is None:
            raise ValueError("Budgeted checkpoint/session requires its cumulative budget supervisor")
        if budget_guard is not None:
            if saved_budget is not None:
                current_budget = budget_guard.reference()
                if any(saved_budget[k] != current_budget[k] for k in ('session_id', 'session_path')):
                    raise ValueError("Cannot change cumulative budget across resume/restart")
            if args.interaction_root is None and saved_interaction is None:
                raise ValueError("Budgeted training requires interaction tracking")
            budget_guard.check()
        if args.interaction_root is not None or saved_interaction is not None:
            interaction = InteractionLedger(args.interaction_root, contract=contract,
                run_dir=ledger.path, resume=saved_interaction,
                prior_history_unknown=bool(args.resume and saved_interaction is None),
                logical_baseline=restored_progress, resume_checkpoint=args.resume, budget_guard=budget_guard)
            interaction.write_session(ledger.path/"interaction-session.json")

        first_mixed_saved = False
        while (attempted < sampling_target if sampling_target is not None else completed < args.groups):
            if attempted >= attempt_cap:
                raise RuntimeError(f"reached total attempt cap {attempt_cap} at {completed}/{args.groups} updates")
            if len(window) == window.maxlen and sum(window) / len(window) > args.max_collapse_rate:
                raise RuntimeError("predeclared rolling collapse-rate limit exceeded; no silent task/seed change")
            task_id = args.task_id_list[attempted % len(args.task_id_list)]
            runtime.select_task(task_id)
            train_ids = training_initial_ids(args)
            init_state_id = train_ids[(attempted // len(args.task_id_list)) % len(train_ids)]
            group_started = time.perf_counter()
            group_interaction = (interaction.group(logical_attempt=attempted+1,
                logical_episode_start=total_episodes, group_size=args.group_size,
                task_id=task_id, init_state_id=init_state_id, reset_seed=args.seed+attempted,
                policy_seed=args.seed+100_000+attempted*args.group_size) if interaction else None)
            try:
                episodes, chunks = collect_group(
                    runtime, group_size=args.group_size, eta=args.eta,
                    init_state_id=init_state_id, reset_seed=args.seed + attempted,
                    policy_seed=args.seed + 100_000 + attempted * args.group_size,
                    episode_id_start=total_episodes, chunk_discount=args.chunk_discount,
                    **({"interaction_observer": group_interaction} if group_interaction else {}),
                )
            except BaseException as exc:
                if group_interaction is not None:
                    group_interaction.aborted(exc)
                raise
            if sampling_target is not None and len(episodes) != args.group_size:
                raise RuntimeError("Incomplete sampling group; refusing to count or save it as complete")
            if group_interaction is not None:
                group_interaction.accepted()
            for row in episode_rows(episodes, attempt=attempted+1, episode_start=total_episodes,
                                    init_state_id=init_state_id, reset_seed=args.seed+attempted,
                                    policy_seed=args.seed+100_000+attempted*args.group_size):
                append_json(ledger.path/"episodes.jsonl", row)
            append_json(ledger.path/"groups.jsonl", dict(attempt=attempted+1,
                task_id=task_id, init_state_id=init_state_id,
                rewards=[float(e.success) for e in episodes],
                group_identity_guard_passed=True,
                initial_observation_digests=[getattr(e,"initial_observation_digest",None) for e in episodes],
                initial_control_digests=[getattr(e,"initial_control_digest",None) for e in episodes]))
            attempted += 1
            total_episodes += len(episodes)
            successes = sum(episode.success for episode in episodes)
            mixed = 0 < successes < len(episodes)
            window.append(0 if mixed else 1)
            update_groups = 0
            update_success = successes / len(episodes)
            metrics = dict(loss=0.0, pg_loss=0.0, kl=0.0, ratio_mean=1.0,
                           clip_fraction=0.0, grad_norm=0.0,
                           optimizer_steps=0.0, chunks=float(len(chunks)),
                           initial_ratio_max_deviation=0.0, initial_logp_max_difference=0.0,
                           grad_nonzero_tensors=0.0, grad_finite=0.0, grad_fp32=0.0)
            if mixed:
                if args.save_first_mixed and not first_mixed_saved:
                    torch.save(dict(episodes=episodes, chunks=chunks, attempt=attempted,
                                    init_state_id=init_state_id), ledger.path/"first-mixed-group.pt")
                    first_mixed_saved = True
                pending_chunks.extend(chunks)
                pending_groups += 1
                pending_successes.append(update_success)
                if pending_groups >= args.groups_per_update:
                    if budget_guard is not None:
                        budget_guard.check()
                    before_update_hash = parameter_hash(runtime.policy, frozen=False)
                    update_metrics = optimize_grpo(
                        runtime.policy, reference, pending_chunks, optimizer,
                        clip_epsilon=args.clip_epsilon, kl_beta=args.kl_beta,
                        epochs=args.epochs, max_grad_norm=args.max_grad_norm,
                        seed=args.seed + completed,
                    )
                    metrics.update(update_metrics)
                    after_update_hash = parameter_hash(runtime.policy, frozen=False)
                    if before_update_hash == after_update_hash:
                        raise RuntimeError("Optimizer returned without changing trainable parameters")
                    if parameter_hash(runtime.policy,frozen=True) != frozen_hash:
                        raise RuntimeError("Frozen parameters changed")
                    append_json(ledger.path/"updates.jsonl", dict(update=completed+1,
                        before_trainable_sha256=before_update_hash,
                        after_trainable_sha256=after_update_hash,
                        trainable_changed=before_update_hash != after_update_hash,
                        frozen_unchanged=True, **metrics))
                    completed += 1
                    update_groups = pending_groups
                    update_success = sum(pending_successes) / pending_groups
                    pending_chunks = []
                    pending_groups = 0
                    pending_successes = []
                    assert_optimizer_precision(runtime.policy, optimizer, args.precision)
            else:
                collapsed += 1

            ledger.log_metrics({
                "attempt": attempted, "update": completed,
                "task_id": task_id, "init_state_id": init_state_id,
                "episodes": total_episodes, "success_rate": update_success,
                "mixed_group": int(mixed), "groups_in_update": update_groups,
                "collapse_rate": sum(window) / len(window), "collapsed_total": collapsed,
                **metrics, "group_s": time.perf_counter() - group_started,
                "elapsed_s": time.perf_counter() - started,
            })
            if update_groups:
                ledger.set_status("running", attempted_groups=attempted,
                                  completed_updates=completed, episodes=total_episodes)
            reached_target = (attempted == sampling_target if sampling_target is not None
                              else completed == args.groups)
            if (update_groups and completed % args.save_every == 0) or reached_target:
                if pending_chunks or pending_groups or pending_successes:
                    raise RuntimeError("Checkpoint requested with pending rollout state")
                if parameter_hash(reference,exclude_vlm=True) != reference_hash:
                    raise RuntimeError("Fixed SFT reference changed")
                if sampling_target is None:
                    last_checkpoint = ledger.path / "checkpoints" / f"update_{completed:04d}" / "pretrained_model"
                    boundary = "after_optimizer_update_with_empty_pending"
                else:
                    # A collapsed tail advances counters/RNG without changing update.
                    last_checkpoint = (ledger.path / "checkpoints" /
                        f"group_{attempted:04d}_update_{completed:04d}" / "pretrained_model")
                    boundary = "after_complete_group_with_empty_pending"
                save_training_checkpoint(
                    runtime, optimizer, last_checkpoint,
                    progress=dict(attempted_groups=attempted, completed_updates=completed,
                                  episodes=total_episodes, collapsed_groups=collapsed,
                                  collapse_window=list(window)),
                    reference_checkpoint=args.reference_checkpoint, precision=args.precision,
                    extra=dict(training_contract=contract, pending_groups=0,
                               resume_boundary=boundary,
                               **({"interaction_accounting": interaction.checkpoint_metadata()} if interaction else {}),
                               **({"resource_budget": budget_guard.reference()} if budget_guard else {})),
                )

        final_audit = dict(frozen_unchanged=parameter_hash(runtime.policy,frozen=True)==frozen_hash,
                           reference_unchanged=parameter_hash(reference,exclude_vlm=True)==reference_hash,
                           trainable_changed_since_start=parameter_hash(runtime.policy,frozen=False)!=initial_trainable_hash,
                           **resource_summary())
        (ledger.path/"audit-final.json").write_text(json.dumps(final_audit,indent=2)+"\n")
        if not final_audit["frozen_unchanged"] or not final_audit["reference_unchanged"]:
            raise RuntimeError("Final frozen/reference audit failed")
        interaction_summary = (interaction.finish("target_reached") if interaction else
            dict(enabled=False, coverage_complete=False, reason="No interaction ledger; physical consumption is untracked"))
        (ledger.path/"interaction-summary.json").write_text(json.dumps(interaction_summary, indent=2)+"\n")
        summary = dict(stopping_mode="sampling_groups" if sampling_target is not None else "updates",
                       termination_reason="sampling_group_target_reached" if sampling_target is not None else "completed_update_target_reached",
                       target_sampling_groups=sampling_target,
                       target_completed_updates=args.groups if sampling_target is None else None,
                       attempted_groups=attempted, completed_updates=completed,
                       collapsed_groups=collapsed,
                       collapse_rate_overall=collapsed / max(attempted, 1),
                       collapse_rate_last_window=sum(window) / len(window) if window else 0.0,
                       episodes=total_episodes, elapsed_s=time.perf_counter() - started,
                       final_checkpoint=str(last_checkpoint) if last_checkpoint else None,
                       reference_checkpoint=args.reference_checkpoint, precision=args.precision,
                       environment_mid_episode_resume=False)
        summary["interaction_accounting"] = interaction_summary
        if budget_guard is not None:
            summary["resource_budget"] = budget_guard.reference()
        (ledger.path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        ledger.set_status("complete", **summary)
        print(json.dumps(summary, indent=2))
        print(f"run_dir={ledger.path}")
    except BaseException as exc:
        if interaction is not None:
            try:
                (ledger.path/"interaction-summary.json").write_text(
                    json.dumps(interaction.finish("failed"), indent=2)+"\n")
            except BaseException as accounting_error:
                (ledger.path/"interaction-accounting-error.txt").write_text(repr(accounting_error)+"\n")
        (ledger.path/"failure-resources.json").write_text(json.dumps(resource_summary(),indent=2)+"\n")
        ledger.set_status("failed", error=repr(exc))
        raise
    finally:
        try:
            if interaction is not None:
                interaction.close()
        finally:
            if runtime is not None:
                runtime.close()


if __name__ == "__main__":
    main()
