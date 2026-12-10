#!/usr/bin/env python
"""Build deterministic MIRACLE paper jobs from benchmark configs."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml


JOB_FIELDS = [
    "job_id",
    "protocol_name",
    "suite",
    "stage",
    "stage_name",
    "mode",
    "task",
    "robot",
    "tasks",
    "robots",
    "variant",
    "env_name",
    "algorithm",
    "encoder",
    "seed",
    "reward_mode",
    "dense_reward",
    "interaction_budget",
    "eval_interval",
    "num_evaluations",
    "eval_variant",
    "config_hash",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiments",
        required=True,
        help="Path to configs/benchmark/paper_experiments.yaml",
    )
    parser.add_argument(
        "--out_dir",
        default=None,
        help="Override output directory for jobs.jsonl, jobs.csv, and manifest.json",
    )
    return parser.parse_args()


def load_yaml(path):
    with path.open("r") as file:
        return yaml.safe_load(file)


def stable_json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def short_hash(*parts):
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode("utf-8"))
    return digest.hexdigest()[:12]


def slug(value):
    return str(value).lower().replace("_", "-").replace(" ", "-")


def resolve_path(path_value, base_path):
    path = Path(path_value)
    if path.is_absolute() or path.exists():
        return path

    relative_path = base_path.parent / path
    if relative_path.exists():
        return relative_path

    return path


def load_selected_algorithms(path):
    if not path.exists():
        return None

    data = load_yaml(path)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("algorithms", "selected_algorithms", "selected"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    return []


def budget_key_for_job(job):
    if job["suite"] == "miracle":
        return job["task"]
    return job["env_name"]


def encoder_for(experiments, stage, algorithm):
    """Per-job encoder, remapped by algorithm family (encoder x algorithm).

    IDM methods get the additive `attention_sum` readout; everything else keeps the
    stage default. The remap only fires when the stage base encoder is the CLS
    `attention_conditioning`, so stages configured with a different encoder are
    untouched.
    """
    base = stage.get("encoder", experiments["default_encoder"])
    by_algo = experiments.get("encoder_by_algorithm", {}) or {}
    if base == "attention_conditioning" and algorithm in by_algo:
        return by_algo[algorithm]
    return base


def single_cell_budget(budget, task, robot):
    """Single-regime budget of one (task, robot) cell, before the mode multiplier."""
    return (
        budget["default"]
        * budget.get("tasks_multipliers", {}).get(task, 1.0)
        * budget.get("robot_multipliers", {}).get(robot, 1.0)
    )


def suite_settings(env_protocol, job, budget_rule="protocol"):
    """budget_rule (multi-cell MIRACLE jobs only):
    - "protocol": default x mode_multiplier; task/robot multipliers do not apply to a
      job spanning several cells (mirrors BaseAgent._get_benchmark_protocol).
    - "sum_single": the sum of the single-regime budgets of every covered
      (task, robot) cell, so each cell gets as much data as its single run did.
    """
    suite_protocol = env_protocol[job["suite"]]
    budget = suite_protocol["interaction_budget"]
    default_budget = budget["default"]
    if default_budget is None:
        interaction_budget = None
    elif job.get("tasks") is not None and budget_rule == "sum_single":
        interaction_budget = int(sum(
            single_cell_budget(budget, task, robot)
            for task in job["tasks"]
            for robot in job["robots"]
        ))
    elif job.get("tasks") is not None and budget_rule != "protocol":
        raise ValueError(f"Unknown budget_rule {budget_rule!r}.")
    else:
        task_multiplier = budget.get("tasks_multipliers", {}).get(
            budget_key_for_job(job), 1.0
        )
        mode_multiplier = budget.get("mode_multipliers", {}).get(job["mode"], 1.0)
        robot_multiplier = budget.get("robot_multipliers", {}).get(
            job.get("robot"), 1.0
        )
        interaction_budget = int(
            default_budget * task_multiplier * mode_multiplier * robot_multiplier
        )

    eval_variant = suite_protocol["eval_variant"]
    if job["suite"] == "miracle" and job.get("variant"):
        eval_variant = [job["variant"]]

    return {
        "interaction_budget": interaction_budget,
        "eval_interval": derive_eval_interval(suite_protocol, interaction_budget),
        "num_evaluations": suite_protocol["num_evaluations"],
        "eval_variant": eval_variant,
    }


def derive_eval_interval(suite_protocol, interaction_budget):
    """Curve points are fixed by num_eval_points; spacing scales with budget.

    eval_interval = interaction_budget / num_eval_points, floored at
    min_eval_interval. Falls back to the static eval_interval when num_eval_points
    is unset or the budget is unbounded.
    """
    eval_interval = suite_protocol["eval_interval"]
    num_eval_points = suite_protocol.get("num_eval_points")
    if interaction_budget and num_eval_points:
        floor = suite_protocol.get("min_eval_interval", 1)
        eval_interval = max(floor, int(interaction_budget // num_eval_points))
    return eval_interval


def add_hash_and_id(experiments, env_protocol, job):
    config_hash = short_hash(
        stable_json(experiments),
        stable_json(env_protocol),
        stable_json(job),
    )
    job_id = "_".join(
        [
            slug(job["suite"]),
            slug(job["stage"]),
            slug(job["stage_name"]),
            slug(job["task"] or job["env_name"]),
            slug(job["robot"] or "+".join(job.get("robots") or []) or "none"),
            slug(job["variant"] or "none"),
            slug(job["algorithm"]),
            f"seed{job['seed']}",
            config_hash[:8],
        ]
    )
    return {"job_id": job_id, **job, "config_hash": config_hash}


def stage_algorithms(stage_name, stage, skipped):
    algorithms = stage["algorithms"]
    if algorithms != "selected":
        return algorithms

    selected_path = Path(stage["selected_algorithms_file"])
    selected = load_selected_algorithms(selected_path)
    if selected is None:
        message = (
            f"Skipping {stage_name}: algorithms are selected but "
            f"{selected_path} does not exist."
        )
        print(message)
        skipped.append({"stage_name": stage_name, "reason": message})
        return None
    if not selected:
        message = f"Skipping {stage_name}: no selected algorithms found in {selected_path}."
        print(message)
        skipped.append({"stage_name": stage_name, "reason": message})
        return None
    return selected


def default_variant(env_protocol, suite):
    variants = env_protocol[suite].get("eval_variant", [])
    if len(variants) == 1:
        return variants[0]
    return None


def derive_reward(experiments, suite, algorithm):
    """Reward settings are a property of the algorithm, not the stage.

    Reference algorithms (PPO/LAPO) get the environment's dense reward; all
    imitation-from-observation algorithms run reward-free.
    """
    references = set(experiments.get("reference_algorithms", []))
    is_reference = algorithm in references
    if suite == "miracle":
        reward_mode = "potential_progress" if is_reference else "none"
    else:
        reward_mode = "default"
    return reward_mode, is_reference


def miracle_cell_groups(stage):
    """(task, robot, tasks, robots) per job. A single-regime job trains one cell and
    carries scalars only; a multi-cell job carries the lists it trains on, plus the
    scalar of the dimension it holds fixed (the override scope key, see
    BaseAgent._resolve_scope_keys)."""
    mode, tasks, robots = stage["mode"], list(stage["tasks"]), list(stage["robots"])
    if mode == "single":
        return [(task, robot, None, None) for task in tasks for robot in robots]
    if mode == "multi_task":
        return [(None, robot, tasks, [robot]) for robot in robots]
    if mode == "multi_embodiment":
        return [(task, None, [task], robots) for task in tasks]
    if mode == "full":
        return [(None, None, tasks, robots)]
    raise ValueError(f"Unknown MIRACLE mode {mode!r}.")


def build_miracle_jobs(experiments, env_protocol, stage_name, stage, algorithms):
    jobs = []
    eval_variants = list(stage["variants"])
    budget_rule = stage.get("budget_rule", "protocol")
    for task, robot, tasks, robots in miracle_cell_groups(stage):
        for algorithm in algorithms:
            for seed in experiments["seed_values"]:
                reward_mode, dense_reward = derive_reward(
                    experiments, stage["suite"], algorithm
                )
                job = {
                    "protocol_name": experiments["protocol_name"],
                    "suite": stage["suite"],
                    "stage": stage["stage"],
                    "stage_name": stage_name,
                    "mode": stage["mode"],
                    "task": task,
                    "robot": robot,
                    "variant": None,
                    "env_name": task or "+".join(tasks),
                    "algorithm": algorithm,
                    "encoder": encoder_for(experiments, stage, algorithm),
                    "seed": seed,
                    "reward_mode": reward_mode,
                    "dense_reward": dense_reward,
                }
                if tasks is not None:
                    # Only multi-cell jobs carry the lists, so single-regime jobs (and
                    # their config hashes) are unchanged.
                    job["tasks"] = tasks
                    job["robots"] = robots
                    if stage.get("cell_weights"):
                        job["cell_weights"] = dict(stage["cell_weights"])
                job.update(suite_settings(env_protocol, job, budget_rule))
                job["eval_variant"] = eval_variants
                jobs.append(add_hash_and_id(experiments, env_protocol, job))
    return jobs


def build_env_jobs(experiments, env_protocol, stage_name, stage, algorithms):
    jobs = []
    variant = default_variant(env_protocol, stage["suite"])
    # Optional stage-level reward and budget overrides; ordinary diagnostic stages
    # inherit both values from env_protocol.
    stage_dense_reward = stage.get("dense_reward")
    stage_budget = stage.get("interaction_budget")
    for env_name in stage["envs"]:
        for algorithm in algorithms:
            for seed in experiments["seed_values"]:
                reward_mode, dense_reward = derive_reward(
                    experiments, stage["suite"], algorithm
                )
                if stage_dense_reward is not None:
                    dense_reward = bool(stage_dense_reward)
                job = {
                    "protocol_name": experiments["protocol_name"],
                    "suite": stage["suite"],
                    "stage": stage["stage"],
                    "stage_name": stage_name,
                    "mode": stage["mode"],
                    "task": None,
                    "robot": None,
                    "variant": variant,
                    "env_name": env_name,
                    "algorithm": algorithm,
                    "encoder": encoder_for(experiments, stage, algorithm),
                    "seed": seed,
                    "reward_mode": reward_mode,
                    "dense_reward": dense_reward,
                }
                job.update(suite_settings(env_protocol, job))
                if stage_budget is not None:
                    job["interaction_budget"] = int(stage_budget)
                    # Re-derive the eval cadence for the overridden budget so the
                    # curve keeps the fixed num_eval_points count.
                    job["eval_interval"] = derive_eval_interval(
                        env_protocol[stage["suite"]], job["interaction_budget"]
                    )
                jobs.append(add_hash_and_id(experiments, env_protocol, job))
    return jobs


def build_real_world_jobs(experiments, env_protocol, stage_name, stage, algorithms, skipped):
    required_fields = ["agent", "tasks", "robots", "mode", "encoder", "reward_mode"]
    missing = [field for field in required_fields if field not in stage]
    if missing:
        message = f"Skipping {stage_name}: missing required fields {missing}."
        print(message)
        skipped.append({"stage_name": stage_name, "reason": message})
        return []
    if not stage["tasks"]:
        message = f"Skipping {stage_name}: no real-world tasks configured."
        print(message)
        skipped.append({"stage_name": stage_name, "reason": message})
        return []
    if not stage["robots"]:
        message = f"Skipping {stage_name}: no real-world robots configured."
        print(message)
        skipped.append({"stage_name": stage_name, "reason": message})
        return []

    jobs = []
    variant = default_variant(env_protocol, stage["suite"])
    for task in stage["tasks"]:
        for robot in stage["robots"]:
            for algorithm in algorithms:
                for seed in experiments["seed_values"]:
                    job = {
                        "protocol_name": experiments["protocol_name"],
                        "suite": stage["suite"],
                        "stage": stage["stage"],
                        "stage_name": stage_name,
                        "mode": stage["mode"],
                        "task": task,
                        "robot": robot,
                        "variant": variant,
                        "env_name": task,
                        "algorithm": algorithm,
                        "encoder": stage["encoder"],
                        "seed": seed,
                        "reward_mode": stage["reward_mode"],
                        "dense_reward": None,
                    }
                    job.update(suite_settings(env_protocol, job))
                    jobs.append(add_hash_and_id(experiments, env_protocol, job))
    return jobs


def build_jobs(experiments, env_protocol):
    jobs = []
    skipped = []
    stages = sorted(
        experiments["stages"].items(),
        key=lambda item: item[1]["order"],
    )

    for stage_name, stage in stages:
        if not stage.get("enabled", False):
            continue

        algorithms = stage_algorithms(stage_name, stage, skipped)
        if algorithms is None:
            continue

        if stage["suite"] == "miracle":
            jobs.extend(build_miracle_jobs(experiments, env_protocol, stage_name, stage, algorithms))
        elif stage["suite"] in ("gym", "d4rl"):
            jobs.extend(build_env_jobs(experiments, env_protocol, stage_name, stage, algorithms))
        elif stage["suite"] == "real_world":
            jobs.extend(
                build_real_world_jobs(
                    experiments, env_protocol, stage_name, stage, algorithms, skipped
                )
            )
        else:
            message = f"Skipping {stage_name}: unknown suite {stage['suite']}."
            print(message)
            skipped.append({"stage_name": stage_name, "reason": message})

    stage_order = {
        stage_name: stage["order"]
        for stage_name, stage in experiments["stages"].items()
    }
    return sorted(jobs, key=lambda job: job_sort_key(stage_order, job)), skipped


def job_sort_key(stage_order, job):
    task_or_env = job["task"] or job["env_name"]
    return (
        stage_order[job["stage_name"]],
        job["suite"],
        job["stage"],
        task_or_env,
        job["robot"] or "+".join(job.get("robots") or []),
        job["variant"] or "",
        job["algorithm"],
        job["seed"],
    )


def write_jobs_jsonl(path, jobs):
    with path.open("w") as file:
        for job in jobs:
            file.write(json.dumps(job) + "\n")


def write_jobs_csv(path, jobs):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=JOB_FIELDS)
        writer.writeheader()
        writer.writerows(jobs)


def write_manifest(path, experiments_path, env_protocol_path, experiments, env_protocol, jobs, skipped):
    counts = Counter((job["stage_name"], job["suite"], job["stage"]) for job in jobs)
    manifest = {
        "protocol_name": experiments["protocol_name"],
        "experiments_path": str(experiments_path),
        "env_protocol_path": str(env_protocol_path),
        "experiments_hash": short_hash(stable_json(experiments)),
        "env_protocol_hash": short_hash(stable_json(env_protocol)),
        "job_count": len(jobs),
        "counts_by_stage": {
            f"{stage_name}/{suite}/{stage}": count
            for (stage_name, suite, stage), count in sorted(counts.items())
        },
        "skipped_stages": skipped,
        "files": {
            "jobs_jsonl": "jobs.jsonl",
            "jobs_csv": "jobs.csv",
        },
        "stage_files": {
            stage_name: {
                "jobs_jsonl": f"stages/{stage_name}/jobs.jsonl",
                "jobs_csv": f"stages/{stage_name}/jobs.csv",
                "manifest": f"stages/{stage_name}/manifest.json",
            }
            for stage_name, stage in sorted(experiments["stages"].items())
            if stage.get("enabled", False)
        },
    }
    with path.open("w") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")


def write_stage_manifest(path, experiments_path, env_protocol_path, experiments, stage_name, jobs, skipped):
    stage = experiments["stages"][stage_name]
    manifest = {
        "protocol_name": experiments["protocol_name"],
        "stage_name": stage_name,
        "suite": stage["suite"],
        "stage": stage["stage"],
        "order": stage["order"],
        "enabled": stage.get("enabled", False),
        "experiments_path": str(experiments_path),
        "env_protocol_path": str(env_protocol_path),
        "job_count": len(jobs),
        "skipped_stages": [item for item in skipped if item.get("stage_name") == stage_name],
        "files": {
            "jobs_jsonl": "jobs.jsonl",
            "jobs_csv": "jobs.csv",
        },
    }
    with path.open("w") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")


def write_stage_outputs(out_dir, experiments_path, env_protocol_path, experiments, jobs, skipped):
    jobs_by_stage = {}
    for job in jobs:
        jobs_by_stage.setdefault(job["stage_name"], []).append(job)

    for stage_name in sorted(experiments["stages"], key=lambda name: experiments["stages"][name]["order"]):
        if not experiments["stages"][stage_name].get("enabled", False):
            continue
        stage_dir = out_dir / "stages" / stage_name
        stage_jobs = jobs_by_stage.get(stage_name, [])
        stage_dir.mkdir(parents=True, exist_ok=True)
        write_jobs_jsonl(stage_dir / "jobs.jsonl", stage_jobs)
        write_jobs_csv(stage_dir / "jobs.csv", stage_jobs)
        write_stage_manifest(
            stage_dir / "manifest.json",
            experiments_path,
            env_protocol_path,
            experiments,
            stage_name,
            stage_jobs,
            skipped,
        )


def print_counts(jobs, experiments):
    stage_order = {
        stage_name: stage["order"]
        for stage_name, stage in experiments["stages"].items()
    }
    counts = Counter((job["stage_name"], job["suite"], job["stage"]) for job in jobs)
    print(f"Built {len(jobs)} jobs")
    for (stage_name, suite, stage), count in sorted(
        counts.items(), key=lambda item: stage_order[item[0][0]]
    ):
        print(f"{stage_name}/{suite}/{stage}: {count}")


def main():
    args = parse_args()
    experiments_path = Path(args.experiments)
    experiments = load_yaml(experiments_path)
    env_protocol_path = resolve_path(experiments["env_protocol"], experiments_path)
    env_protocol = load_yaml(env_protocol_path)
    out_dir = Path(args.out_dir or experiments["outputs"]["jobs_dir"])

    jobs, skipped = build_jobs(experiments, env_protocol)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jobs_jsonl(out_dir / "jobs.jsonl", jobs)
    write_jobs_csv(out_dir / "jobs.csv", jobs)
    write_manifest(
        out_dir / "manifest.json",
        experiments_path,
        env_protocol_path,
        experiments,
        env_protocol,
        jobs,
        skipped,
    )
    write_stage_outputs(out_dir, experiments_path, env_protocol_path, experiments, jobs, skipped)
    print_counts(jobs, experiments)


if __name__ == "__main__":
    main()
