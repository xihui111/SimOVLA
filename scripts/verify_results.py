"""Recompute the released result tables without torch, a simulator, or research archives."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    with (ROOT / "tables" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def matrix(name, with_split):
    models = defaultdict(dict)
    for r in rows(name):
        tag = r["model"], r.get("split", "b6")
        key = r["scene_id"], int(r["evaluation_seed"])
        steps = int(r["steps"])
        value = int(r["success"])
        if key in models[tag] or not (1 <= steps <= 280 and value in (0, 1)):
            raise ValueError(f"Invalid or duplicate row {tag}/{key}")
        models[tag][key] = value
    for (model, split), items in models.items():
        baseline = models["SFT", split]
        scenes = {i for i, _ in items}
        seeds = {seed for _, seed in items}
        expected = (10, 2) if with_split else (50, 10)
        if set(items) != set(baseline) or (len(scenes), len(seeds)) != expected or len(items) != math.prod(expected):
            raise ValueError(f"Invalid paired evaluation coverage for {model}/{split}")
    return models


def compute():
    accepted = json.loads((ROOT / "accepted.json").read_text(encoding="utf-8"))
    task0, task1 = matrix("task0_eval.csv", False), matrix("task1_eval.csv", True)
    t0 = {model: {"successes": sum(v.values()), "episodes": len(v)} for (model, _), v in task0.items()}
    if t0 != accepted["task0_b6"]:
        raise ValueError("B6 readback differs from accepted counts")
    for r in accepted["task1_eval"]:
        v = task1[r["model"], r["split"]]
        if (sum(v.values()), len(v)) != (r["successes"], r["episodes"]):
            raise ValueError("Task1 readback differs from accepted counts")
    for r in accepted["task1_pairs"]:
        ref, cand = (task1[r[key], r["split"]] for key in ("reference", "candidate"))
        values = Counter(f"n{ref[key]}{cand[key]}" for key in ref)
        if any(values[k] != r[k] for k in ("n00", "n01", "n10", "n11")):
            raise ValueError("Task1 readback differs from the accepted pairing")
    rates = [100*sum(task1[f"Task1-S{seed}", "test"].values())/20 for seed in (17, 29, 43)]
    assert math.isclose(mean(rates), accepted["task1_test"]["mean_pct"])
    assert math.isclose(stdev(rates), accepted["task1_test"]["sample_sd_pp"])
    pairs = rows("task3-pairs.csv")
    diag = {"baseline_successes": sum(r["baseline_success"] == "True" for r in pairs),
            "modified_successes": sum(r["suppress_z_success"] == "True" for r in pairs),
            "modified_actions": sum(int(r["suppress_z_modified_steps"]) for r in pairs),
            "actual_steps": sum(int(r["baseline_steps"])+int(r["suppress_z_steps"]) for r in pairs)}
    assert all(accepted["task3"][k] == v for k, v in diag.items())
    records = rows("task5-performance.csv")
    abba = {int(r["threads"]): [] for r in records}
    for r in records:
        if r["tag"] != "profile":
            abba[int(r["threads"])].append(r)
    assert all(len(jobs) == 2 for jobs in abba.values())
    throughput = {t: 3600/median(float(r[f"g{i}_s"]) for r in jobs for i in (2, 3, 4)) for t, jobs in abba.items()}
    wall = {t: sum(float(r["trainer_s"]) for r in jobs) for t, jobs in abba.items()}
    gain = throughput[2]/throughput[4]-1
    adopt = accepted["task5"]["recorded_behavior_equivalent"] and gain >= .2 and wall[2] <= wall[4]
    assert math.isclose(gain, accepted["task5"]["throughput_change_fraction"]) and adopt == accepted["task5"]["adopt_omp2"]
    return {"task0": t0, "task1_test_rates_pct": rates, "task1_mean_pct": mean(rates),
            "task1_sample_sd_pp": stdev(rates), "task3": diag, "task5_group_per_hour": throughput,
            "task5_total_trainer_s": wall, "task5_adopt_omp2": adopt}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    print(json.dumps(compute(), indent=2))
