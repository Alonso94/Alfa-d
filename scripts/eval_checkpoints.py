#!/usr/bin/env python
"""Offline evaluation of the per-eval-point snapshots a training job wrote with
run_job.py --snapshot_dir: every snapshot is scored on every robot x task the job
trained on and every eval variant (Demo + the jitter-scale dose-response levels),
with deterministic actions on the same paired eval seeds the in-loop eval uses.

Splitting eval from training keeps multi-cell regimes inside the 24 h limit: the
in-loop eval of a full-regime job (12 cells x 6 variants) costs more env steps than
its training budget. Curves are written through the agent's own result writer, so
they land in the canonical benchmark_results layout (no run_tag unless given) and
collect_paper_results.py reads them unchanged.

Resumable: steps already in the result curves are skipped and curves are flushed
after every snapshot, so a job killed at the time limit is simply resubmitted.

    uv run python scripts/eval_checkpoints.py \
        --jobs_file artifacts/jobs/miracle_paper/stages/miracle_full/jobs.jsonl \
        --job_index 0 --snapshot_dir checkpoints/snapshots/miracle_full/<job_id>
"""

import argparse
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run_job  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs_file", required=True)
    p.add_argument("--job_index", type=int, required=True)
    p.add_argument("--snapshot_dir", required=True,
                   help="directory of step<N>.pt files written by run_job.py --snapshot_dir")
    p.add_argument("--eval_scales", default="0.25,0.5,1.0,1.5,2.0",
                   help="jitter scales of the dose response; must match the single regime")
    p.add_argument("--eval_scale_variant", default="TestJitter")
    p.add_argument("--eval_extra_variants", default="Demo")
    p.add_argument("--run_tag", default=None,
                   help="results namespace; default None = the canonical path the collectors read")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def load_existing_curves(agent):
    """Seed agent.results with curves already on disk; return the steps every curve has."""
    done = None
    for robot, by_task in agent.results.items():
        for task, by_variant in by_task.items():
            for variant, curve in by_variant.items():
                path = Path(agent._result_dir(robot, task, variant)) / f"{agent.seed}.npy"
                steps = set()
                if path.exists():
                    data = np.load(path)
                    curve["steps"] = [int(s) for s in data[:, 0]]
                    curve["scores"] = [float(s) for s in data[:, 1]]
                    steps = set(curve["steps"])
                done = steps if done is None else done & steps
    return done or set()


def main():
    args = parse_args()
    job = run_job.resolve_job(run_job.load_jobs(Path(args.jobs_file)), job_index=args.job_index)
    snapshots = sorted(Path(args.snapshot_dir).glob("step*.pt"))
    if args.dry_run:
        print(f"job={job['job_id']} tasks={run_job.job_tasks(job)} robots={run_job.job_robots(job)}")
        print(f"{len(snapshots)} snapshots in {args.snapshot_dir}")
        return
    if not snapshots:
        raise FileNotFoundError(f"No step*.pt snapshots in {args.snapshot_dir}")

    run_job.apply_eval_variants(job, Namespace(
        eval_scales=args.eval_scales, eval_scale_variant=args.eval_scale_variant,
        eval_extra_variants=args.eval_extra_variants))
    alfa_d = run_job.import_alfa_d()
    agent = run_job.build_agent(alfa_d, job, use_wandb=False)
    agent.run_metadata = dict(job, eval_source="offline_snapshots", snapshot_dir=str(args.snapshot_dir))
    agent.run_tag = args.run_tag
    agent.deterministic_eval = True
    agent.flush_results_on_eval = True
    alfa_d.ALGORITHMS[job["algorithm"]](agent)

    done = load_existing_curves(agent)
    for snapshot in snapshots:
        # step<N>.pt carries N = interaction_steps (BaseAgent.evaluate names it).
        if int(snapshot.stem[len("step"):]) in done:
            continue
        agent.load_policy(snapshot)
        agent.evaluate()
    agent.close()


if __name__ == "__main__":
    main()
