#!/usr/bin/env python
"""Run one Alfa-d experiment from jobs.jsonl or direct CLI fields."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml


WANDB_PARAMS_FILE = Path(__file__).resolve().parents[1] / "wandb_params.yaml"


def load_wandb_params(path=WANDB_PARAMS_FILE):
    """Export keys from wandb_params.yaml as env vars so wandb.init can auth.

    The file is gitignored and optional; existing env vars take precedence.
    """
    if not path.exists():
        return
    data = yaml.safe_load(path.read_text()) or {}
    for key, value in data.items():
        if value is None:
            continue
        os.environ.setdefault(str(key), str(value))


OVERRIDE_FIELDS = [
    "interaction_budget",
    "eval_interval",
    "num_evaluations",
    "eval_variant",
]

ALGORITHM_OVERRIDES_DIR = Path("configs/config_overrides/algorithm")

PAPER_EXPERIMENTS_FILE = Path("configs/benchmark/paper_experiments.yaml")
# Used only if paper_experiments.yaml is missing/unreadable, so a direct run
# still gets the reference algorithms' reward wiring right.
FALLBACK_REFERENCE_ALGORITHMS = ["PPO", "LAPO"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs_file", default=None, help="Path to jobs.jsonl")
    parser.add_argument("--job_id", default=None, help="Full job id, or numeric row index for compatibility")
    parser.add_argument("--job_index", type=int, default=None, help="Zero-based row index in jobs.jsonl")

    parser.add_argument("--suite", choices=["miracle", "gym", "d4rl", "real_world"], default=None)
    parser.add_argument("--env_name", default=None)
    parser.add_argument("--task", default=None,
                        help="MIRACLE task; comma-separated for multi_task/full.")
    parser.add_argument("--robot", default=None,
                        help="MIRACLE robot; comma-separated for multi_embodiment/full.")
    parser.add_argument("--variant", default="Demo")
    parser.add_argument("--mode", default="single")
    parser.add_argument("--algorithm", default=None)
    parser.add_argument("--pre_training_transitions", type=int, default=None,
                        help="override the algorithm's learner-interaction budget "
                             "(LABCO's inverse-model pre-training set). Mirrors the "
                             "flag of the same name on run_sim_proxy.py so a coverage "
                             "sweep can be run on a benchmark embodiment rather than "
                             "only on the pointmass proxy. Recorded in run_metadata.")
    parser.add_argument("--encoder", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reward_mode", default=None,
                        help="Metadata label only; nothing consumes it at runtime. Default: "
                             "derived from the algorithm.")
    parser.add_argument("--dense_reward", action=argparse.BooleanOptionalAction, default=None,
                        help="Use the environment's dense reward. Default: ON for the reference "
                             "algorithms (PPO/LAPO), off for the reward-free IfO algorithms. "
                             "Without this, MIRACLE returns the raw task score, which is 0 "
                             "almost everywhere -- a reference run then has no gradient at all.")
    parser.add_argument("--experiments", default=str(PAPER_EXPERIMENTS_FILE),
                        help="Protocol file supplying reference_algorithms for the reward default.")
    parser.add_argument("--env_protocol", default="configs/benchmark/env_protocol.yaml")

    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--interaction_budget", type=int, default=None,
                        help="Override the protocol-derived interaction budget for direct CLI runs.")
    parser.add_argument("--wandb_tag", action="append", default=[],
                        help="Extra wandb tag to attach to this run; repeat for multiple tags.")
    # --- reset-perturbation study (mirrors scripts/run_sim_proxy.py) ---
    parser.add_argument("--eval_scales", default=None,
                        help="Comma-separated jitter scales evaluated at EVERY eval point "
                             "(e.g. '0,0.25,0.5,1'). Gives per-scale learning curves and makes "
                             "best-checkpoint selection robustness-aware, since selection uses "
                             "the mean over eval variants. Scale 0 == Demo.")
    parser.add_argument("--eval_scale_variant", default="TestJitter",
                        help="Variant whose jitter magnitude --eval_scales scales.")
    parser.add_argument("--eval_extra_variants", default=None,
                        help="Comma-separated named variants appended to the eval set, e.g. "
                             "'RealResetJitter' (not reachable via --eval_scales: it uses the "
                             "separate REAL_RESET_*_BOUND constants).")
    parser.add_argument("--train_variant", default=None,
                        help="Variant injected on TRAINING resets (default: the env's clean layout).")
    parser.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=False,
                        help="Ramp reset jitter over training, sampling a scale per reset.")
    parser.add_argument("--curriculum_target", type=float, default=1.0)
    parser.add_argument("--curriculum_hold", type=float, default=0.25)
    parser.add_argument("--curriculum_variant", default="TestJitter")
    parser.add_argument("--run_tag", default=None,
                        help="Namespaces the results tree so training regimes at one seed "
                             "do not overwrite each other.")
    parser.add_argument("--save_policy", default=None,
                        help="Checkpoint base path; '<path>.best.pt' captures the best eval.")
    parser.add_argument("--snapshot_dir", default=None,
                        help="Write '<dir>/step<N>.pt' at every eval point, for offline "
                             "evaluation with scripts/eval_checkpoints.py. Curves are then "
                             "also flushed at every eval, so a time-limit kill keeps them.")
    parser.add_argument("--cell_weights", default=None, metavar="TASK=N,...",
                        help="Multi-cell runs: visit each TASK's cells N times per cycle "
                             "(e.g. FixColour=2), so per-pair interaction can match the "
                             "single-regime budgets. Default: uniform.")
    parser.add_argument("--algorithm_set", action="append", default=[], metavar="KEY=VALUE",
                        help="Per-run algorithm hyperparameter (dotted KEY, YAML VALUE), merged "
                             "over the scoped override files and recorded in the run metadata, "
                             "e.g. --algorithm_set use_proprio=true. Repeatable.")
    parser.add_argument("--resume_state", default=None,
                        help="Training-state file for chained 24 h segments: resumed from if "
                             "it exists, rewritten at every eval point, replaced by "
                             "'<path>.done' on completion (a later segment then exits at once).")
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


def load_jobs(path):
    jobs = []
    with path.open("r") as file:
        for line in file:
            line = line.strip()
            if line:
                jobs.append(json.loads(line))
    return jobs


def resolve_job(jobs, job_id=None, job_index=None):
    if job_index is not None:
        if 0 <= job_index < len(jobs):
            return jobs[job_index]
        raise ValueError(f"Job index {job_index} is outside 0-{len(jobs) - 1}.")

    if job_id is None:
        raise ValueError("Provide --job_index or --job_id with --jobs_file.")

    for job in jobs:
        if str(job.get("job_id")) == job_id:
            return job

    if job_id.isdigit():
        index = int(job_id)
        if 0 <= index < len(jobs):
            return jobs[index]

    raise ValueError(f"Job {job_id} not found in jobs file.")


def budget_key_for_job(job):
    if job["suite"] == "miracle":
        return job["task"]
    return job["env_name"]


def suite_settings(env_protocol, job):
    suite_protocol = env_protocol[job["suite"]]
    budget = suite_protocol["interaction_budget"]
    default_budget = budget["default"]
    if default_budget is None:
        interaction_budget = None
    else:
        task_multiplier = budget.get("tasks_multipliers", {}).get(
            budget_key_for_job(job), 1.0
        )
        mode_multiplier = budget.get("mode_multipliers", {}).get(job["mode"], 1.0)
        interaction_budget = int(default_budget * task_multiplier * mode_multiplier)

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
    """Mirror of build_paper_jobs.derive_eval_interval: curve points are fixed by
    num_eval_points and the spacing scales with the budget."""
    eval_interval = suite_protocol["eval_interval"]
    num_eval_points = suite_protocol.get("num_eval_points")
    if interaction_budget and num_eval_points:
        floor = suite_protocol.get("min_eval_interval", 1)
        eval_interval = max(floor, int(interaction_budget // num_eval_points))
    return eval_interval


def add_hash_and_id(env_protocol, job):
    config_hash = short_hash(stable_json(env_protocol), stable_json(job))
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


def validate_direct_args(args):
    if not args.suite:
        raise ValueError("Direct CLI mode requires --suite.")
    if not args.algorithm:
        raise ValueError("Direct CLI mode requires --algorithm.")
    if not args.encoder:
        raise ValueError("Direct CLI mode requires --encoder.")
    if args.suite == "miracle":
        if not args.task or not args.robot:
            raise ValueError("MIRACLE direct runs require --task and --robot.")
    elif args.suite in ("gym", "d4rl"):
        if not args.env_name:
            raise ValueError(f"{args.suite} direct runs require --env_name.")


def load_reference_algorithms(path):
    """Reference algorithms (PPO/LAPO) per the paper protocol, with a fallback."""
    try:
        experiments = load_yaml(Path(path)) or {}
    except (OSError, yaml.YAMLError):
        return set(FALLBACK_REFERENCE_ALGORITHMS)
    return set(experiments.get("reference_algorithms") or FALLBACK_REFERENCE_ALGORITHMS)


def derive_reward(references, suite, algorithm):
    """Mirror of build_paper_jobs.derive_reward for the direct CLI path.

    Reward wiring is a property of the ALGORITHM, not the stage: references get the
    environment's dense reward, IfO algorithms run reward-free.
    """
    is_reference = algorithm in references
    if suite == "miracle":
        reward_mode = "potential_progress" if is_reference else "none"
    else:
        reward_mode = "default"
    return reward_mode, is_reference


def build_direct_job(args):
    validate_direct_args(args)
    env_protocol = load_yaml(Path(args.env_protocol))

    references = load_reference_algorithms(args.experiments)
    default_reward_mode, default_dense_reward = derive_reward(
        references, args.suite, args.algorithm
    )
    # Explicit CLI flags stay authoritative; None means "use the derived default".
    reward_mode = args.reward_mode if args.reward_mode is not None else default_reward_mode
    dense_reward = args.dense_reward if args.dense_reward is not None else default_dense_reward

    task = args.task if args.suite == "miracle" else None
    env_name = args.task if args.suite == "miracle" else args.env_name
    robot = args.robot if args.suite == "miracle" else None
    tasks = robots = None
    if args.suite == "miracle" and args.mode != "single":
        tasks = [t.strip() for t in args.task.split(",") if t.strip()]
        robots = [r.strip() for r in args.robot.split(",") if r.strip()]
        # Scalar = the dimension the mode holds fixed (override scope key).
        task = tasks[0] if len(tasks) == 1 else None
        robot = robots[0] if len(robots) == 1 else None
        env_name = "+".join(tasks)
    variant = args.variant if args.suite == "miracle" else env_protocol[args.suite]["eval_variant"][0]

    job = {
        "protocol_name": "local_direct",
        "suite": args.suite,
        "stage": "direct",
        "stage_name": f"direct_{args.suite}",
        "mode": args.mode,
        "task": task,
        "robot": robot,
        "variant": variant,
        "env_name": env_name,
        "algorithm": args.algorithm,
        "encoder": args.encoder,
        "seed": args.seed,
        "reward_mode": reward_mode,
        "dense_reward": dense_reward,
    }
    if tasks is not None:
        job["tasks"] = tasks
        job["robots"] = robots
    job.update(suite_settings(env_protocol, job))
    if args.interaction_budget is not None:
        job["interaction_budget"] = args.interaction_budget
        # Keep the curve point count fixed when the budget is overridden.
        job["eval_interval"] = derive_eval_interval(
            env_protocol[args.suite], job["interaction_budget"]
        )
    return add_hash_and_id(env_protocol, job)


def benchmark_protocol_override(job):
    return {field: job[field] for field in OVERRIDE_FIELDS if field in job}


# Local mirror of alfa_d.overrides — kept here so --dry_run avoids the alfa_d
# package import (~2.5s). Keep in sync with src/alfa_d/overrides.py.
def deep_merge(base, overlay):
    if not overlay:
        return base
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _override_paths(root, scope, name):
    scope = [str(s) for s in scope if s is not None]
    for i in range(1, len(scope) + 1):
        yield root.joinpath(*scope[:i], f"{name}.yaml")


def load_overlay(root, scope, name):
    overlay = {}
    used = []
    for path in _override_paths(root, scope, name):
        if not path.exists():
            continue
        with path.open("r") as f:
            data = yaml.safe_load(f) or {}
        if not data:
            continue
        deep_merge(overlay, data)
        used.append(str(path))
    return overlay, used


def scope_for_job(job):
    """Mirror of BaseAgent._resolve_scope_keys for dry-run previews."""
    suite = job["suite"]
    if suite != "miracle":
        return [suite, job["env_name"]]
    keys = [suite, job["mode"]]
    if job["mode"] == "single":
        keys += [job["robot"], job["task"]]
    elif job["mode"] == "multi_task":
        keys.append(job["robot"])
    elif job["mode"] == "multi_embodiment":
        keys.append(job["task"])
    return keys


def load_algorithm_overrides(job):
    return load_overlay(
        ALGORITHM_OVERRIDES_DIR,
        scope_for_job(job),
        name=job["algorithm"].lower(),
    )


def import_alfa_d():
    src_path = Path(__file__).resolve().parents[1] / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))
    import alfa_d

    return alfa_d


def job_tasks(job):
    """Tasks a MIRACLE job trains on: the multi-cell list, else the single task."""
    return list(job.get("tasks") or [job["task"]])


def job_robots(job):
    return list(job.get("robots") or [job["robot"]])


def build_agent(alfa_d, job, use_wandb):
    override = benchmark_protocol_override(job)
    suite = job["suite"]

    if suite == "miracle":
        robots = job_robots(job)
        if "pointmass" in robots and robots != ["pointmass"]:
            # canonicalize_robot is one env-wide flag; it cannot differ per robot.
            raise ValueError("pointmass cannot share a run with other robots.")
        return alfa_d.MiracleAgent(
            tasks=job_tasks(job),
            robot_types=robots,
            seed=job["seed"],
            encoder=job["encoder"],
            mode=job["mode"],
            use_wandb=use_wandb,
            reward_mode=job["reward_mode"],
            dense_reward=job["dense_reward"],
            benchmark_protocol_override=override,
            # pointmass's own geometry doesn't match the demonstrator robot's, so its
            # demo tokens need z/rotation/size canonicalized -- the same choice
            # run_sim_proxy.py/run_realworld.py already hardcode for this robot.
            canonicalize_robot=(robots == ["pointmass"]),
        )

    if suite == "gym":
        return alfa_d.GymAgent(
            env_name=job["env_name"],
            seed=job["seed"],
            encoder=job["encoder"],
            use_wandb=use_wandb,
            benchmark_protocol_override=override,
        )

    if suite == "d4rl":
        return alfa_d.D4RLAgent(
            env_name=job["env_name"],
            seed=job["seed"],
            encoder=job["encoder"],
            use_wandb=use_wandb,
            benchmark_protocol_override=override,
            dense_reward=bool(job.get("dense_reward")),
        )

    if suite == "real_world":
        raise NotImplementedError(
            "Real-world runs do not go through run_job.py. RealWorldAgent IS implemented "
            "(src/alfa_d/agents/real_world_agent.py); use scripts/run_realworld.py, which "
            "adds the hardware kwargs, preflight, transfer profiles and run_tag namespacing "
            "this entrypoint does not provide."
        )

    raise ValueError(f"Unsupported suite: {suite}")


def resolve_args_to_job(args):
    if args.jobs_file:
        if args.suite:
            raise ValueError("Use either --jobs_file mode or direct --suite mode, not both.")
        job = resolve_job(load_jobs(Path(args.jobs_file)), args.job_id, args.job_index)
    else:
        if args.job_id is not None or args.job_index is not None:
            raise ValueError("--job_id and --job_index require --jobs_file.")
        job = build_direct_job(args)
    if args.cell_weights:
        job = dict(job, cell_weights={task: int(n) for task, n in
                                      (item.split("=") for item in args.cell_weights.split(","))})
    return job


def apply_eval_variants(job, args):
    """Register a synthetic variant per jitter scale into the eval set (MIRACLE only)."""
    if job["suite"] != "miracle":
        return
    from miracle import ENV_CONFIGS
    eval_variants = []
    if args.eval_scales:
        scales = [float(x) for x in args.eval_scales.split(",") if x.strip()]
        for s in scales:
            eval_variants.append(f"{args.eval_scale_variant}_s{s:g}")
        # Registered per task: the base variant's jitter bounds are task-specific.
        for task in job_tasks(job):
            variants = ENV_CONFIGS[task]["variants"]
            base_cfg = variants[args.eval_scale_variant]
            for s, name in zip(scales, eval_variants):
                cfg = dict(base_cfg)
                cfg["jitter_scale"] = s
                variants[name] = cfg
    for extra in (args.eval_extra_variants or "").split(","):
        extra = extra.strip()
        if extra and extra not in eval_variants:
            eval_variants.append(extra)
    if eval_variants:
        job["eval_variant"] = eval_variants


def apply_train_regime(agent, job, args):
    """Training reset distribution: a fixed variant, or a jitter curriculum."""
    if job["suite"] != "miracle":
        return
    from miracle import ENV_CONFIGS
    import numpy as _np
    if (args.curriculum or args.train_variant) and (len(job_tasks(job)) > 1 or len(job_robots(job)) > 1):
        raise ValueError("--curriculum/--train_variant pin one (task, robot); "
                         "they are not supported for multi-cell runs.")
    if args.curriculum:
        agent.train_options = {
            "task_name": job["task"], "robot_type": job["robot"],
            "variant_config": dict(ENV_CONFIGS[job["task"]]["variants"][args.curriculum_variant]),
        }
        rng = _np.random.RandomState(job["seed"])
        hold, target = args.curriculum_hold, args.curriculum_target

        def schedule(progress, rng=rng, hold=hold, target=target):
            # U(0, s_max) per reset: keeps scale~0 (where the demos live) in the mix.
            s_max = target * min(1.0, max(0.0, (progress - hold) / max(1e-9, 1.0 - hold)))
            return float(rng.uniform(0.0, s_max)) if s_max > 0 else 0.0

        agent.jitter_curriculum = schedule
    elif args.train_variant and args.train_variant != "Demo":
        agent.train_options = {
            "task_name": job["task"], "robot_type": job["robot"],
            "variant_config": ENV_CONFIGS[job["task"]]["variants"][args.train_variant],
        }


def run_job(job, use_wandb, args=None):
    resume_state = getattr(args, "resume_state", None)
    if resume_state and os.path.exists(resume_state + ".done"):
        print(f"{job['job_id']} already completed ({resume_state}.done); nothing to do.")
        return
    if resume_state and args.curriculum:
        raise ValueError("--resume_state does not restore the jitter-curriculum RNG.")
    alfa_d = import_alfa_d()
    if args is not None:
        apply_eval_variants(job, args)
    Algorithm = alfa_d.ALGORITHMS[job["algorithm"]]
    agent = build_agent(alfa_d, job, use_wandb)
    # Multi-cell schedule weights ({task: cells per cycle}); absent = uniform cycle.
    agent.cell_weights = job.get("cell_weights")
    agent.run_metadata = dict(job)
    save_base = None
    if args is not None:
        agent.run_tag = args.run_tag
        if args.save_policy:
            save_base = args.save_policy[:-3] if args.save_policy.endswith(".pt") else args.save_policy
            agent.best_checkpoint_path = save_base + ".best.pt"
        agent.deterministic_eval = True
        if args.snapshot_dir:
            agent.snapshot_dir = args.snapshot_dir
            agent.flush_results_on_eval = True
        apply_train_regime(agent, job, args)
        agent.cli_algorithm_overrides = parse_algorithm_set(args.algorithm_set)
    resuming = bool(resume_state) and os.path.exists(resume_state)
    if resuming:
        import torch
        # The wandb run id must be known before Algorithm() calls wandb.init.
        agent.wandb_run_id = torch.load(resume_state, map_location="cpu",
                                        weights_only=False).get("wandb_run_id")
    algorithm = Algorithm(agent)
    if args is not None and getattr(args, "pre_training_transitions", None) is not None:
        # Set after construction: the constructor reads the configured value, and the
        # attribute is consumed when pre-training starts.
        algorithm.pre_training_transitions = args.pre_training_transitions
        agent.run_metadata["pre_training_transitions_override"] = args.pre_training_transitions
        print(f"pre_training_transitions override: {args.pre_training_transitions}")
    if resume_state:
        agent.resume_state_path = resume_state
        if resuming:
            agent.resume_training_state(resume_state)
    algorithm.run()
    # Guarantee a checkpoint at the predetermined budget K, independent of whether
    # any ".best.pt" was ever saved -- this is the policy used for main-paper numbers.
    if save_base:
        agent.save_policy(save_base + ".final.pt")
    agent.close()
    if resume_state:
        Path(resume_state + ".done").touch()
        if os.path.exists(resume_state):
            os.remove(resume_state)


def parse_algorithm_set(items):
    """['a.b=1', 'c=true'] -> {'a': {'b': 1}, 'c': True}; values are parsed as YAML."""
    import yaml
    overrides = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--algorithm_set expects KEY=VALUE, got {item!r}")
        node = overrides
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(value)
    return overrides


def main():
    args = parse_args()
    load_wandb_params()
    if args.wandb_tag:
        existing = os.environ.get("WANDB_TAGS", "")
        extra = ",".join(args.wandb_tag)
        os.environ["WANDB_TAGS"] = f"{existing},{extra}" if existing else extra
    job = resolve_args_to_job(args)

    if args.dry_run:
        overrides, override_files = load_algorithm_overrides(job)
        cli = parse_algorithm_set(args.algorithm_set)
        if cli:
            overrides = deep_merge(overrides, cli)
            override_files = list(override_files) + ["--algorithm_set"]
        preview = dict(job)
        if override_files:
            preview["algorithm_override_files"] = override_files
            preview["algorithm_overrides"] = overrides
        print(json.dumps(preview, indent=2, sort_keys=True))
        return

    run_job(job, args.wandb, args)


if __name__ == "__main__":
    main()
