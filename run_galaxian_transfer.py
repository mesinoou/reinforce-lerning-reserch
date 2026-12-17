"""Paired RAM object-channel transfer: Space Invaders -> Galaxian."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import run_input_hypotheses as runner
from run_all_objects import TerminalProgress
from advantage_transfer import read_source_checkpoint, source_argument_defaults
from object_channels import GALAXIAN, target_extraction_spec


def build_plan(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0., .5])
    parser.add_argument("--total-steps", type=int, default=2_000_000)
    parser.add_argument("--eval-interval", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--status-interval", type=int, default=30)
    parser.add_argument("--allow-intermediate-source", action="store_true")
    for flag in ("dry-run", "smoke", "resume", "cpu"):
        parser.add_argument("--"+flag, action="store_true")
    args = parser.parse_args(argv)
    args.gpus = [None] if args.cpu else args.gpus.split(",")
    if len(set(args.gpus)) != len(args.gpus) or (not args.cpu and not all(g.isdigit() for g in args.gpus)):
        parser.error("Specify distinct numeric GPUs")
    if args.smoke:
        args.total_steps, args.eval_interval, args.eval_episodes = 4096, 2048, 1
    seeds = args.seeds or ([0] if args.smoke else [0, 1, 2])
    if len(set(seeds)) != len(seeds) or min(seeds) < 0 or args.alphas != [0., .5]:
        parser.error("Use distinct nonnegative seeds and --alphas 0 0.5")
    if min(args.total_steps, args.eval_interval, args.eval_episodes, args.status_interval) <= 0:
        parser.error("Steps, episodes and intervals must be positive")
    source = read_source_checkpoint(args.source_checkpoint)
    p = source["payload"]
    steps = p.get("steps", p.get("environment_steps"))
    seed = p.get("seed", source["runtime"].get("seed"))
    if source["input_mode"] != "object_channels" or seed != 0 or not steps or steps < 1:
        parser.error("Require object_channels_256 / seed 0 with known positive step count")
    if not args.smoke and steps != 14_000_000 and not args.allow_intermediate_source:
        parser.error(f"Teacher saved at step {steps}; explicitly fix a different teacher with --allow-intermediate-source")
    print(f"Teacher: {source['path']} (steps={steps}, SHA-256={source['sha256']})", file=sys.stderr)
    print("RAM only: inspect Galaxian missile, diving enemy and formation coverage before research runs.",
          file=sys.stderr)
    extraction = target_extraction_spec()
    shared = dict(env=GALAXIAN, source_checkpoint=source["path"],
                  expected_source_sha256=source["sha256"],
                  expected_extraction=json.dumps(extraction, sort_keys=True),
                  total_steps=args.total_steps, eval_interval=args.eval_interval,
                  eval_episodes=args.eval_episodes, eval_seed=100000,
                  checkpoint_interval=args.eval_interval,
                  random_eval_episodes=1 if args.smoke else 20,
                  progress_interval_updates=1 if args.smoke else 10)
    jobs = [dict(id=f"alpha_{alpha:g}/seed_{s}", seed=s,
                 arguments=dict(shared, seed=s, transfer_alpha=alpha))
            for s in seeds for alpha in args.alphas]
    plan = dict(paired_seeds=True, smoke=args.smoke, code=runner.code_identity(),
                target_extraction_spec=extraction, source_code=source.get("code"),
                source_steps=steps, source_seed=seed, source_sha256=source["sha256"],
                source_path=source["path"], inherited=source_argument_defaults(source),
                object_channel_spec=p["object_channel_spec"], jobs=jobs)
    plan["plan_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return args, plan


def main(argv=None):
    args, plan = build_plan(argv)
    root = args.output_root.resolve()
    if args.dry_run:
        print(json.dumps(dict(plan, gpus=args.gpus, output_root=str(root)), indent=2))
        return
    teacher_path = args.source_checkpoint.resolve()
    if root in teacher_path.parents or teacher_path.parent in root.parents:
        raise ValueError("Choose a separate target output root")
    if args.resume and not (root/"experiment_plan.json").is_file():
        raise ValueError("Cannot resume without experiment_plan.json")
    root.mkdir(parents=True, exist_ok=True)
    with runner.lock_root(root):
        if not args.resume and any(p.name != "scheduler.lock" for p in root.iterdir()):
            raise ValueError("Use an empty output root or --resume")
        print(runner.preflight(sys.executable, args.gpus, 1, args.cpu), flush=True)
        with TerminalProgress(root, plan, args.status_interval):
            ok = runner.run_plan(plan, root, args.gpus, sys.executable, args.resume, args.cpu,
                                 trainer=Path(__file__).resolve().with_name("ocatari_target_transfer.py"))
        if not ok:
            raise SystemExit(f"Check {root}/scheduler/alpha_*/seed_*/console.log")
        from compare_transfer_runs import compare
        print(compare(root, root/("smoke_checks" if args.smoke else "comparison"), "stochastic"))


if __name__ == "__main__":
    main()
