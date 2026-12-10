#!/usr/bin/env python
"""Submit one paper experiment stage as a SLURM array."""

import argparse
import json
import shlex
import subprocess
from pathlib import Path

import yaml


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, help="Stage name, e.g. miracle_feasibility")
    parser.add_argument("--jobs_dir", default="artifacts/jobs/miracle_paper")
    parser.add_argument("--slurm_dir", default="slurm")
    parser.add_argument("--cluster_config", default=None, help="Optional cluster-specific YAML config")
    parser.add_argument("--max_parallel", type=int, default=None)
    parser.add_argument("--script", default=None,
                        help="sbatch script; default <slurm_dir>/<stage>.sbatch")
    parser.add_argument("--export", action="append", default=[],
                        help="Extra KEY=VALUE for the job environment; repeatable.")
    parser.add_argument("--dependency", default=None,
                        help="sbatch --dependency for the first segment, e.g. afterany:123")
    parser.add_argument("--segments", type=int, default=1,
                        help="Submit N copies of the array, each afterany the previous: 24 h "
                             "chain segments for runs that resume (run_job.py --resume_state).")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--submit", action="store_true")
    return parser.parse_args()


def load_manifest(path):
    with path.open("r") as file:
        return json.load(file)


def load_yaml(path):
    with path.open("r") as file:
        return yaml.safe_load(file) or {}


def stage_config(cluster_config, stage_name):
    stage = cluster_config.get("stages", {}).get(stage_name, {}) or {}
    sbatch = dict(cluster_config.get("sbatch", {}) or {})
    array = dict(cluster_config.get("array", {}) or {})
    environment = dict(cluster_config.get("environment", {}) or {})

    if "sbatch" in stage or "array" in stage or "environment" in stage:
        sbatch.update(stage.get("sbatch", {}) or {})
        array.update(stage.get("array", {}) or {})
        environment.update(stage.get("environment", {}) or {})
    else:
        sbatch.update(stage)

    return sbatch, array, environment


def sbatch_options(sbatch):
    options = []
    option_map = {
        "nodes": "--nodes",
        "ntasks": "--ntasks",
        "cpus_per_task": "--cpus-per-task",
        "mem_per_cpu": "--mem-per-cpu",
        "time": "--time",
        "gres": "--gres",
        "constraint": "--constraint",
        "output": "--output",
        "error": "--error",
    }

    account = sbatch.get("account")
    if account is not None:
        options.extend(["-A", str(account)])

    for key, flag in option_map.items():
        value = sbatch.get(key)
        if value is not None:
            options.append(f"{flag}={value}")

    return options


def export_option(environment, extra=()):
    values = list(extra) + [
        f"{key}={value}"
        for key, value in sorted(environment.items())
        if value is not None
    ]
    if not values:
        return None
    return "--export=ALL," + ",".join(values)


def sbatch_command(args, job_count, cluster_config, dependency=None):
    sbatch = {}
    array = {}
    environment = {}
    if cluster_config:
        sbatch, array, environment = stage_config(cluster_config, args.stage)

    max_parallel = args.max_parallel
    if max_parallel is None:
        max_parallel = array.get("max_parallel")

    array_spec = f"0-{job_count - 1}"
    if max_parallel:
        array_spec = f"{array_spec}%{max_parallel}"
    script_path = Path(args.script) if args.script else Path(args.slurm_dir) / f"{args.stage}.sbatch"
    if not script_path.exists():
        raise FileNotFoundError(f"Missing SLURM script: {script_path}")

    command = ["sbatch", "--parsable", f"--array={array_spec}"]
    if dependency:
        command.append(f"--dependency={dependency}")
    command.extend(sbatch_options(sbatch))
    export_flag = export_option(environment, args.export)
    if export_flag:
        command.append(export_flag)
    command.append(str(script_path))
    return command


def main():
    args = parse_args()
    if args.dry_run and args.submit:
        raise ValueError("Use either --dry_run or --submit, not both.")

    manifest_path = Path(args.jobs_dir) / "stages" / args.stage / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing stage manifest: {manifest_path}")

    cluster_config = None
    if args.cluster_config:
        cluster_config = load_yaml(Path(args.cluster_config))

    manifest = load_manifest(manifest_path)
    job_count = manifest["job_count"]
    if job_count < 1:
        print(f"Stage {args.stage} has no jobs to submit.")
        return

    dependency = args.dependency
    for segment in range(args.segments):
        command = sbatch_command(args, job_count, cluster_config, dependency)
        print(shlex.join(command))
        if not args.submit:
            dependency = f"afterany:<segment {segment} job id>"
            continue
        job_id = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
        print(f"segment {segment}: {job_id}")
        dependency = f"afterany:{job_id.split(';')[0]}"


if __name__ == "__main__":
    main()
