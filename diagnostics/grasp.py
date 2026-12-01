"""Test a bounded vertical-command intervention on the frozen D29 subset."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "d29"))
import diagnostic_replay as original


def proposed_start(actions, contact_step, threshold):
    for step in range(contact_step + 1, len(actions) + 1):
        if actions[step - 1, 0, 2] > threshold:
            return step
    raise ValueError("Archived case does not have an upward command after contact")


def apply_override(action, step, start, window, treatment):
    command = action.copy()
    if treatment and start <= step < start + window and command[0, 2] > 0:
        command[0, 2] = 0
    return command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("baseline", "suppress-z"))
    for key in ("project", "checkpoint", "vlm", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    import numpy as np

    plan = original.load(ROOT / "protocol.json")["task3"]
    model = plan["model"]
    case_runner = original.replay_case

    def tracked_case(engine, runtime, base, pool, model, case, folder, every, study):
        case_id = case["case_id"]
        frozen = plan["cases"][case_id]
        historical = np.load(original.KIT / "actions" / case_id / f"{model}.npy", allow_pickle=False)
        start = proposed_start(historical, frozen["first_contact_step"], plan["positive_z_threshold"])
        pre_step = runtime.env.step
        actions = []
        changes = []

        def dispatch(action, *call, **kwargs):
            step = len(actions) + 1
            action = np.array(action, copy=True)
            original.require(action.shape == (1, 7) and np.isfinite(action).all(), "unexpected action")
            if step <= start:
                ref = historical[step - 1]
                original.require(action.dtype == ref.dtype and action.tobytes() == ref.tobytes(),
                                 f"{case_id} pre-intervention action differs at step {step}")
            used = apply_override(action, step, start, plan["window_steps"], args.arm == "suppress-z")
            if used.tobytes() != action.tobytes():
                changes.append({"step": step, "requested_z": float(action[0, 2]), "executed_z": float(used[0, 2])})
            recorded = used.copy()
            result = pre_step(used, *call, **kwargs)
            actions.append(recorded)
            return result

        runtime.env.step = dispatch
        try:
            result = case_runner(engine, runtime, base, pool, model, case, folder, every, study)
        finally:
            runtime.env.step = pre_step
        sent = np.stack(actions)
        np.save(folder / "executed-actions.npy", sent, allow_pickle=False)
        original.dump(folder / "intervention.json", {"arm": args.arm, "historical_first_contact_step":
            frozen["first_contact_step"], "window_start": start, "window_steps": plan["window_steps"],
            "modified": changes, "requested_file": "actions.npy", "executed_file": "executed-actions.npy",
            "executed_action_sha256": original.array_sha(sent)})
        if args.arm == "baseline":
            original.require(result["match"]["exact_replay"] and not changes, f"{case_id} baseline drift")
        else:
            original.require(changes and changes[0]["step"] == start, f"{case_id} intervention not reached")
        return result

    original.replay_case = tracked_case
    sys.argv = [sys.argv[0], "replay", "--project", str(args.project), "--checkpoint", str(args.checkpoint),
                "--vlm", str(args.vlm), "--out", str(args.out), "--model", model, "--capture-every", "8"]
    for case_id in plan["cases"]:
        sys.argv.extend(("--case", case_id))
    original.main()


if __name__ == "__main__":
    main()
