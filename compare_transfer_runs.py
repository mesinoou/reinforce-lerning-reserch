#!/usr/bin/env python3
"""Compare matched target seeds against alpha=0 using fixed-seed evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from compare_representations import (
    SHARED_CONDITION_KEYS, last_evaluation, policy_curve, read_csv, read_json,
    write_csv, write_json,
)
import matplotlib.pyplot as plt
import numpy as np
from summarize_input_hypotheses import describe, normalized_auc


def validate_pair(baseline, transfer):
    keys = SHARED_CONDITION_KEYS + [
        "input_mode", "seed", "source_checkpoint_sha256", "survival_bonus", "death_penalty",
    ]
    a, b = baseline["arguments"], transfer["arguments"]
    different = [key for key in keys if a.get(key) != b.get(key)]
    for key in ("object_channel_spec", "target_extraction_spec"):
        if baseline.get(key) != transfer.get(key):
            different.append(key)
    if different:
        raise ValueError(f"Target conditions differ beyond alpha: {different}")
    if not a.get("source_checkpoint_sha256"):
        raise ValueError("Source identity is missing")
    initial = baseline.get("initial_target_sha256")
    if not initial or initial != transfer.get("initial_target_sha256"):
        raise ValueError("Target initial parameters are not identical")


def curve_auc(curve, interval=None):
    area = normalized_auc(curve, interval)
    if area is None:
        raise ValueError("Cannot extrapolate outside the evaluation interval")
    return area


def compare(root: Path, output: Path, policy: str):
    runs = {}
    plan_path = root / "experiment_plan.json"
    plan = read_json(plan_path) if plan_path.is_file() else {}
    planned = {j["id"]: j["arguments"] for j in plan.get("jobs", [])} if plan.get("paired_seeds") else {}
    elapsed = {}
    status_path = root / "scheduler_status.json"
    statuses = read_json(status_path)["jobs"] if planned and status_path.is_file() else {}
    wall = {}
    if planned and set(planned) != {p.relative_to(root).as_posix() for p in root.glob("alpha_*/seed_*")}:
        raise ValueError("Expected exactly the runs listed in the paired plan")
    for folder in sorted(root.glob("alpha_*/seed_*")):
        if not (folder / "summary.json").is_file():
            raise ValueError(f"Run has not completed: {folder}")
        config = read_json(folder / "config.json")
        args = config["arguments"]
        alpha, seed = float(args["transfer_alpha"]), int(args["seed"])
        key = (alpha, seed)
        summary = read_json(folder / "summary.json")
        elapsed[key] = summary.get("elapsed_seconds")
        status = statuses.get(folder.relative_to(root).as_posix(), {})
        wall[key] = status.get("wall_seconds")
        if wall[key] is None and status.get("finished_at") and status.get("started_at"):
            wall[key] = (datetime.fromisoformat(status["finished_at"]) -
                         datetime.fromisoformat(status["started_at"])).total_seconds()
        if planned:
            job = planned[folder.relative_to(root).as_posix()]
            if (any(args.get(k) != v for k, v in job.items() if not k.startswith("expected_"))
                    or args.get("source_checkpoint_sha256") != plan["source_sha256"]
                    or not summary.get("source_model_unchanged")
                    or any(config.get(k) != plan[k] for k in ("object_channel_spec", "target_extraction_spec"))):
                raise ValueError(f"Teacher, conditions or extraction differ from plan: {folder}")
        if key in runs:
            raise ValueError(f"Duplicate alpha/seed: {key}")
        evaluations = read_csv(folder / "periodic_evaluation.csv")
        curve = policy_curve(evaluations, policy)
        final = last_evaluation(evaluations, "final", policy)
        if (0 not in curve or not np.isfinite(list(curve.values())).all()
                or max(curve) != args["total_steps"] or int(final["env_steps"]) != args["total_steps"]):
            raise ValueError(f"Incomplete learning budget: {folder}")
        if planned:
            if any(float(r["episodes"]) != args["eval_episodes"] for r in evaluations if r["policy"] == policy):
                raise ValueError(f"Unexpected evaluation episode count: {folder}")
            expected = {0, args["total_steps"]}
            interval, rollout = args["eval_interval"], args["rollout_steps"]
            for step in range(interval, args["total_steps"], interval):
                expected.add(min(args["total_steps"], ((step + rollout - 1)//rollout)*rollout))
            if set(curve) != expected:
                raise ValueError(f"Missing or unexpected evaluation steps: {folder}")
        runs[key] = (config, curve, float(final["raw_return_mean"]))
    alphas = sorted({alpha for alpha, _ in runs})
    if not alphas or alphas[0] != 0.0 or len(alphas) < 2:
        raise ValueError("Require alpha=0 and at least one transfer condition")
    seeds = sorted(seed for alpha, seed in runs if alpha == 0.0)
    grid = sorted(runs[(0.0, seeds[0])][1])
    reference = runs[(0.0, seeds[0])][0]["arguments"]
    for alpha in alphas:
        if sorted(seed for a, seed in runs if a == alpha) != seeds:
            raise ValueError("Conditions must contain the same target seeds")
        for seed in seeds:
            config, curve, _ = runs[(alpha, seed)]
            validate_pair(runs[(0.0, seed)][0], config)
            if any(config["arguments"].get(key) != reference.get(key) for key in SHARED_CONDITION_KEYS + ["input_mode", "source_checkpoint_sha256"]):
                raise ValueError("Across-seed aggregation requires identical settings and the same fixed teacher")
            if sorted(curve) != grid:
                raise ValueError("Evaluation grids differ; do not compare unequal budgets/grids")

    rows = []
    interval = (0, reference["total_steps"])
    fig, ax = plt.subplots(figsize=(9, 5))
    for alpha in alphas:
        matrix = np.asarray([[runs[(alpha, s)][1][step] for step in grid] for s in seeds])
        mean = matrix.mean(axis=0)
        label = f"alpha={alpha:g}" + (" (no transfer)" if alpha == 0.0 else "")
        ax.plot(grid, mean, marker="o", label=label)
        if len(seeds) > 1:
            sem = matrix.std(axis=0, ddof=1) / np.sqrt(len(seeds))
            ax.fill_between(grid, mean - sem, mean + sem, alpha=0.15)
        for seed in seeds:
            _, curve, final = runs[(alpha, seed)]
            _, baseline_curve, baseline_final = runs[(0.0, seed)]
            rows.append({
                "alpha": alpha, "seed": seed, "policy": policy,
                "elapsed_seconds": elapsed[alpha, seed],
                "worker_wall_seconds": wall[alpha, seed],
                "final_raw_return": final, "normalized_auc": curve_auc(curve, interval),
                "final_minus_baseline": final - baseline_final,
                "auc_minus_baseline": curve_auc(curve, interval) - curve_auc(baseline_curve, interval),
            })
    prefix = "SMOKE ONLY - " if plan.get("smoke") else ""
    ax.set_title(f"{prefix}{reference['env']}: Advantage transfer ({policy}, {len(seeds)} target seeds)")
    ax.set_xlabel("Target environment steps")
    ax.set_ylabel("Evaluation raw return" + (" (mean +/- SEM)" if len(seeds) > 1 else ""))
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"transfer_evaluation_{policy}.png", dpi=180)
    plt.close(fig)
    write_csv(output / f"paired_metrics_{policy}.csv", rows, list(rows[0]))
    write_json(output / f"comparison_{policy}.json", {
        "policy": policy, "target_seeds": seeds, "alphas": alphas,
        "source_sha256": reference["source_checkpoint_sha256"],
        "source_checkpoint": reference["source_checkpoint"],
        "conditional_on_one_fixed_source": True,
        "smoke": bool(plan.get("smoke")),
        "auc_interval": interval, "actual_evaluation_steps": grid,
        "paired_differences": {
            str(a): {metric: describe([r[metric] for r in rows if r["alpha"] == a])
                     for metric in ("auc_minus_baseline", "final_minus_baseline")}
            for a in alphas if a != 0.
        },
        "note": "Single source model held fixed. One target seed is exploratory; SEM is across target seeds, not evaluation episodes.",
        "paired_metrics": rows,
    })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--policy", choices=["deterministic", "stochastic"], default="stochastic")
    args = parser.parse_args()
    plan = args.root/"experiment_plan.json"
    name = "smoke_checks" if plan.exists() and read_json(plan).get("smoke") else "comparison"
    print(compare(args.root, args.output_dir or args.root / name, args.policy).resolve())


if __name__ == "__main__":
    main()
