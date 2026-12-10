#!/usr/bin/env python
"""Collect MIRACLE paper job results into tidy CSVs."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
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

RUN_METRIC_FIELDS = [
    "result_file",
    "final_success",
    "auc",
    "max_success",
    "steps_to_threshold",
    "num_eval_points",
    "completed",
]

GROUP_FIELDS = [
    "suite",
    "stage",
    "task",
    "robot",
    "variant",
    "env_name",
    "algorithm",
    "encoder",
]

SUMMARY_FIELDS = GROUP_FIELDS + [
    "n_seeds",
    "final_success_mean",
    "final_success_std",
    "final_success_ci95",
    "auc_mean",
    "auc_std",
    "auc_ci95",
    "max_success_mean",
    "collapse_rate",
    "steps_to_threshold_mean_or_nan",
    "gap_jitter",
]


# Column order for the learning-curve grid; tasks not listed are appended
# alphabetically after these.
TASK_ORDER = ["MoveToRegion", "FixColour", "MoveToCorner", "FindDupe", "MakeLine"]

# Panel order for the gym/d4rl diagnostic curve row; envs not listed are
# appended alphabetically after these.
DIAGNOSTIC_ENV_ORDER = ["pointmaze-full", "pointmaze-partial", "antmaze-transfer"]

# Pretty titles drawn under the diagnostic env icons.
DIAGNOSTIC_LABEL = {
    "pendulum": "Pendulum",
    "pointmaze-full": "PointMaze full",
    "pointmaze-partial": "PointMaze partial",
    "antmaze-transfer": r"PointMaze$\to$AntMaze",
}

# Reference "task-good" thresholds drawn as horizontal dashed lines on each
# diagnostic panel. None = no line drawn.
TASK_GOOD = {
    "pendulum": -150.0,
    "pointmaze-full": 0.9,
    "pointmaze-partial": 0.9,
    "antmaze-transfer": 0.5,
}

# Canonical algorithm order for curves and legends; algorithms not listed are
# appended alphabetically after these.
ALGORITHM_ORDER = [
    "PPO", "LAPO", "BCO", "LABCO", "GAIFO", "DIFO", "GALAPO",
    "IQLearn", "LSIQ", "SMODICE", "OSMODICE", "ODICE", "DILO",
]


def order_algorithms(names):
    """Sort algorithm names by the canonical benchmark order."""
    rank = {name: i for i, name in enumerate(ALGORITHM_ORDER)}
    return sorted(names, key=lambda a: (rank.get(a, len(rank)), a))


def variant_scale(variant):
    """Jitter scale a variant represents: Demo is 0, "<base>_s<scale>" parses its
    suffix (the naming run_job.py::apply_eval_variants mints), anything else is
    unscaled and sorts last."""
    if variant == "Demo":
        return 0.0
    match = re.search(r"_s([0-9]*\.?[0-9]+)$", variant)
    return float(match.group(1)) if match else float("inf")


def order_variants(names):
    """Dose-response order: Demo, then ascending jitter scale, then the rest."""
    return sorted(names, key=lambda v: (variant_scale(v), v))


# Core vs stress task split for the MIRACLE headline aggregates. Read from the
# protocol's `task_roles:` block when present; these are the fallback constants.
CORE_TASKS_DEFAULT = ["MoveToRegion", "FixColour", "MoveToCorner"]
STRESS_TASKS_DEFAULT = ["MakeLine"]


# Reference (reward-using) algorithms are starred in figures and tables to set
DISPLAY_NAMES = {"PPO": "PPO*", "LAPO": "LAPO*"}


def display_name(algorithm):
    return DISPLAY_NAMES.get(algorithm, algorithm)


# Display-only smoothing for the learning-curve grids. The per-episode score is
# near-binary, so a seed mean over 5 seeds lands on multiples of 1/5 (and, within a
# seed, on multiples of 1/num_evaluations). Raw curves therefore hop between a small
# set of levels and the Demo / low-jitter panels read as noise rather than as trends.
# EVERY number in the tables is computed from the RAW curves -- this affects only the
# drawn line and its band.
CURVE_SMOOTH_WINDOW = 9


def _display_smooth(values, window=CURVE_SMOOTH_WINDOW):
    """Centred rolling mean, edge-preserving. DISPLAY ONLY."""
    values = np.asarray(values, dtype=float)
    if window is None or window < 2 or len(values) < window:
        return values
    out = np.empty_like(values)
    half = window // 2
    for i in range(len(values)):
        lo, hi = max(0, i - half), min(len(values), i + half + 1)
        out[i] = values[lo:hi].mean()
    return out


# Categorical palette for the learning-curve grid; unknown algorithms fall
# back to the matplotlib default cycle.
ALGORITHM_COLORS = {
    "PPO": "#4c78a8",
    "LAPO": "#f58518",
    "LABCO": "#54a24b",
    "GAIFO": "#e45756",
    "DIFO": "#72b7b2",
    "DILO": "#b279a2",
    "IQLearn": "#9c755f",
    "LSIQ": "#ff9da7",
    "SMODICE": "#79706e",
    "OSMODICE": "#d3b484",
    "BCO": "#bab0ab",
}


# Icons used as panel/row/column headers in the curve grids (scripts/icons/).
ICONS_DIR = Path(__file__).resolve().parent / "icons"


def load_icon(name):
    """RGBA array for scripts/icons/<name>.png, or None if missing."""
    path = ICONS_DIR / f"{name}.png"
    if not path.exists():
        return None
    try:
        import matplotlib.image as mpimg
        return mpimg.imread(path)
    except Exception:
        return None


def draw_score_guides(ax, levels=(0.5, 1.0)):
    """Dashed horizontal references at fixed task-score levels.

    Only the leftmost column carries y tick labels, so without these a reader
    cannot judge the level a curve reaches in any other cell -- which is exactly
    the cross-cell comparison the grid exists to support. Drawn behind the
    curves; 1.0 doubles as the task ceiling.
    """
    for y in levels:
        ax.axhline(y, color="0.45", linestyle=(0, (4, 3)), linewidth=0.6,
                   alpha=0.75, zorder=0.5)


def place_icon(fig, ax, img, where="bottom", target_in=0.5, pad_in=0.06, label=None):
    """Square icon tile (black border) beside ax, with an optional bold title below.

    where: "bottom"/"top" centre the icon under/over the panel (column header),
    "left" centres it on the panel row (row header). Preserves the icon aspect.
    """
    if img is None:
        return
    pos = ax.get_position()
    fw, fh = fig.get_figwidth(), fig.get_figheight()
    aspect = img.shape[1] / img.shape[0]
    h, w = target_in / fh, target_in * aspect / fw
    if where == "bottom":
        x0, y0 = pos.x0 + (pos.width - w) / 2, pos.y0 - pad_in / fh - h
    elif where == "top":
        x0, y0 = pos.x0 + (pos.width - w) / 2, pos.y1 + pad_in / fh
    else:  # left
        x0, y0 = pos.x0 - w - pad_in / fw, pos.y0 + (pos.height - h) / 2
    iax = fig.add_axes([x0, y0, w, h])
    iax.imshow(img)
    iax.axis("off")
    if label:
        fig.text(x0 + w / 2, y0 - 0.008, label, ha="center", va="top",
                 fontsize=9, fontweight="bold")


def fmt_steps(value):
    """Compact axis tick label, e.g. 1500000 -> 1.5M, 50000 -> 50K."""
    if value >= 1e6:
        return f"{value / 1e6:.1f}".rstrip("0").rstrip(".") + "M"
    if value >= 1e3:
        return f"{value / 1e3:.0f}K"
    return f"{value:.0f}"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, help="Path to paper protocol YAML")
    parser.add_argument("--jobs_file", required=True, help="Path to paper jobs.jsonl")
    parser.add_argument("--base_dir", default="benchmark_results")
    parser.add_argument("--band", default="ci",
                        choices=["ci", "se", "sd", "iqr", "none"],
                        help="shaded band around each learning curve (default: "
                             "%(default)s). 'se' is 2.78x narrower than 'ci' at "
                             "five seeds and is the usual fix when bands swamp "
                             "the panels; 'iqr' resists a single outlying seed.")
    parser.add_argument("--ci_level", type=float, default=0.95,
                        help="confidence level for seed-level intervals "
                             "(default: %(default)s). 0.90 narrows every interval "
                             "by ~23%% at five seeds. Note: cell_summary.csv keeps "
                             "its *_ci95 column NAMES whatever the level, so write "
                             "a non-default level to a separate --out_dir.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument(
        "--run_tag", default=None,
        help="Read results from the <run_tag> subdirectory BaseAgent._result_dir "
             "writes to when --run_tag was passed to run_job.py (namespaces a "
             "run apart from the default/untagged one at the same seed).",
    )
    return parser.parse_args()


def load_yaml(path):
    with path.open("r") as file:
        return yaml.safe_load(file)


def load_jobs(path):
    jobs = []
    with path.open("r") as file:
        for line in file:
            line = line.strip()
            if line:
                jobs.append(json.loads(line))
    return jobs


def csv_value(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return value


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field)) for field in fieldnames})


def threshold_from_protocol(protocol):
    stages = protocol.get("stages", {})
    feasibility = stages.get("miracle_feasibility") or protocol.get("miracle_feasibility", {})
    return feasibility.get("feasibility_threshold", 0.70)


def result_path(base_dir, job, run_tag=None):
    robot = job.get("robot") or "dummy_robot"
    task = job.get("task") or job.get("env_name")
    variant = job.get("variant") or "default"
    path = (
        base_dir
        / job["suite"]
        / job["mode"]
        / robot
        / task
        / variant
        / job["algorithm"]
        / job["encoder"]
    )
    if run_tag:
        path = path / run_tag
    return path / f"{job['seed']}.npy"


def load_curve(path):
    arr = np.load(path, allow_pickle=False)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected [N,2] result array, got {arr.shape}")
    steps = np.asarray(arr[:, 0], dtype=float)
    scores = np.asarray(arr[:, 1], dtype=float)
    ok = np.isfinite(steps) & np.isfinite(scores)
    steps = steps[ok]
    scores = scores[ok]
    if len(steps) == 0:
        return steps, scores
    order = np.argsort(steps)
    return steps[order], scores[order]


def auc(steps, scores, budget):
    if len(steps) < 2 or not budget:
        return float("nan")
    clipped_steps = np.clip(steps, 0, budget)
    return float(np.trapezoid(scores, clipped_steps) / budget)


def steps_to_threshold(steps, scores, threshold):
    hits = steps[scores >= threshold]
    if len(hits) == 0:
        return float("nan")
    return float(hits[0])


def discovered_variants(base_dir, job):
    """Variant directories actually on disk for this job's cell.

    run_job.py mints per-scale variants ("TestJitter_s0.5", ...) at RUNTIME from
    --eval_scales, so jobs.jsonl still records only the base eval_variant list.
    Trusting the jobs file would silently drop the whole dose-response sweep, so
    discover from the results tree and fall back to the recorded list.
    """
    recorded = list(job.get("eval_variant") or [])
    if job["suite"] != "miracle":
        return recorded
    cell_dir = (Path(base_dir) / job["suite"] / job["mode"]
                / (job.get("robot") or "dummy_robot")
                / (job.get("task") or job.get("env_name")))
    if not cell_dir.is_dir():
        return recorded
    leaf = Path(job["algorithm"]) / job["encoder"] / f"{job['seed']}.npy"
    found = [d.name for d in cell_dir.iterdir() if d.is_dir() and (d / leaf).exists()]
    # Keep recorded-but-missing variants so they still surface in missing_runs.csv.
    return order_variants(set(found) | set(recorded)) if found else recorded


def cells_for_job(job, base_dir=None):
    """Yield one cell per evaluation variant the job covers."""
    if job.get("tasks"):
        # Multi-cell regimes: one curve per (robot, task) the job trained on.
        for task in job["tasks"]:
            for robot in job["robots"]:
                yield from cells_for_job(
                    dict(job, task=task, robot=robot, tasks=None, robots=None), base_dir)
        return
    if job["suite"] == "miracle" and job.get("variant") is None:
        variants = (discovered_variants(base_dir, job) if base_dir is not None
                    else (job.get("eval_variant") or []))
        for variant in variants:
            cell = dict(job)
            cell["variant"] = variant
            yield cell
    else:
        yield job


def collect_rows(jobs, base_dir, threshold, run_tag=None):
    eval_rows = []
    run_rows = []
    missing_rows = []

    cells = (cell for raw_job in jobs for cell in cells_for_job(raw_job, base_dir))
    for job in cells:
        path = result_path(base_dir, job, run_tag=run_tag)
        row_base = {field: job.get(field) for field in JOB_FIELDS}
        if not path.exists():
            missing = row_base.copy()
            missing["expected_result_file"] = str(path)
            missing_rows.append(missing)

            run = row_base.copy()
            run.update({
                "result_file": str(path),
                "final_success": float("nan"),
                "auc": float("nan"),
                "max_success": float("nan"),
                "steps_to_threshold": float("nan"),
                "num_eval_points": 0,
                "completed": False,
            })
            run_rows.append(run)
            continue

        try:
            steps, scores = load_curve(path)
            final_success = float(scores[-1]) if len(scores) else float("nan")
            max_success = float(np.max(scores)) if len(scores) else float("nan")
            run_auc = auc(steps, scores, job.get("interaction_budget"))
            threshold_step = steps_to_threshold(steps, scores, threshold)
            completed = bool(len(scores) > 0)
        except Exception as exc:
            missing = row_base.copy()
            missing["expected_result_file"] = str(path)
            missing["error"] = str(exc)
            missing_rows.append(missing)

            final_success = float("nan")
            max_success = float("nan")
            run_auc = float("nan")
            threshold_step = float("nan")
            steps = np.array([])
            scores = np.array([])
            completed = False

        for step, score in zip(steps, scores):
            eval_row = row_base.copy()
            eval_row.update({
                "step": float(step),
                "success": float(score),
                "result_file": str(path),
            })
            eval_rows.append(eval_row)

        run = row_base.copy()
        run.update({
            "result_file": str(path),
            "final_success": final_success,
            "auc": run_auc,
            "max_success": max_success,
            "steps_to_threshold": threshold_step,
            "num_eval_points": int(len(scores)),
            "completed": completed,
        })
        run_rows.append(run)

    return eval_rows, run_rows, missing_rows


def finite_values(rows, key):
    values = []
    for row in rows:
        value = row.get(key)
        if value is not None and not (isinstance(value, float) and math.isnan(value)):
            values.append(float(value))
    return values


def mean(values):
    if not values:
        return float("nan")
    return float(np.mean(values))


def std(values):
    if len(values) < 2:
        return 0.0 if len(values) == 1 else float("nan")
    return float(np.std(values, ddof=1))


# Confidence level for every seed-level interval in this module and in the table
# scripts that import from it. 0.95 reproduces the published tables exactly; the
# t-criticals below match the values this table previously hard-coded.
CI_LEVEL = 0.95


# How the shaded band around each learning curve is computed. "ci" is the
# Student-t interval on the seed mean (the published choice, and the widest);
# "se" is one standard error, 2.78x narrower at five seeds; "sd" is one seed
# standard deviation; "iqr" spans the 25th-75th seed percentiles, which is
# robust to a single outlying seed; "none" draws no band.
BAND_MODE = "ci"


def set_band_mode(mode):
    global BAND_MODE
    BAND_MODE = mode
    return BAND_MODE


def band_halfwidth(aligned):
    """Lower/upper offsets for the curve band, per BAND_MODE. aligned is [n_seeds, T]."""
    n = aligned.shape[0]
    if n < 2 or BAND_MODE == "none":
        return None, None
    se = aligned.std(axis=0, ddof=1) / math.sqrt(n)
    if BAND_MODE == "ci":
        d = _tcrit(n) * se
    elif BAND_MODE == "se":
        d = se
    elif BAND_MODE == "sd":
        d = aligned.std(axis=0, ddof=1)
    elif BAND_MODE == "iqr":
        lo = np.percentile(aligned, 25, axis=0)
        hi = np.percentile(aligned, 75, axis=0)
        return lo, hi
    else:
        raise ValueError(f"unknown BAND_MODE {BAND_MODE!r}")
    mean = aligned.mean(axis=0)
    return mean - d, mean + d


def band_label():
    return {"ci": f"{ci_label()}% CI", "se": "$\\pm$1 s.e.",
            "sd": "$\\pm$1 s.d.", "iqr": "inter-quartile range",
            "none": "no band"}[BAND_MODE]


def set_ci_level(level):
    """Set the module-wide confidence level (e.g. 0.90). Returns the level."""
    global CI_LEVEL
    CI_LEVEL = float(level)
    return CI_LEVEL


def ci_label():
    """The level as it should read in a caption, e.g. '95' or '90'."""
    return f"{CI_LEVEL * 100:g}"


def _tcrit(n, level=None):
    """Two-sided Student-t critical value for n samples at the current level."""
    level = CI_LEVEL if level is None else level
    try:
        from scipy import stats
        return float(stats.t.ppf(0.5 + level / 2.0, n - 1))
    except Exception:
        # Fallback if scipy is unavailable; covers the seed counts actually used.
        table = {0.95: {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776},
                 0.90: {2: 6.314, 3: 2.920, 4: 2.353, 5: 2.132}}
        broad = {0.95: 1.96, 0.90: 1.645}
        return table.get(level, {}).get(n, broad.get(level, 1.96))


def ci95(values):
    """Half-width of the CI_LEVEL interval. Named for its original 95% default;
    the level is whatever set_ci_level() last selected."""
    if len(values) < 2:
        return 0.0 if len(values) == 1 else float("nan")
    return float(_tcrit(len(values)) * np.std(values, ddof=1) / math.sqrt(len(values)))


def group_key(row):
    return tuple(row.get(field) for field in GROUP_FIELDS)


def summarize_cells(run_rows, threshold):
    groups = defaultdict(list)
    for row in run_rows:
        groups[group_key(row)].append(row)

    summary_rows = []
    for key, rows in sorted(groups.items()):
        base = dict(zip(GROUP_FIELDS, key))
        finals = finite_values(rows, "final_success")
        aucs = finite_values(rows, "auc")
        maxes = finite_values(rows, "max_success")
        threshold_steps = finite_values(rows, "steps_to_threshold")
        completed_rows = [row for row in rows if row.get("completed")]
        collapse_count = sum(
            1
            for row in completed_rows
            if not math.isnan(row.get("max_success", float("nan")))
            and not math.isnan(row.get("final_success", float("nan")))
            and row["final_success"] < threshold
            and row["max_success"] >= threshold
        )
        collapse_rate = (
            collapse_count / len(completed_rows)
            if completed_rows else float("nan")
        )
        base.update({
            "n_seeds": len(finals),
            "final_success_mean": mean(finals),
            "final_success_std": std(finals),
            "final_success_ci95": ci95(finals),
            "auc_mean": mean(aucs),
            "auc_std": std(aucs),
            "auc_ci95": ci95(aucs),
            "max_success_mean": mean(maxes),
            "collapse_rate": collapse_rate,
            "steps_to_threshold_mean_or_nan": mean(threshold_steps),
            "gap_jitter": float("nan"),
        })
        summary_rows.append(base)

    add_ifo_metrics(summary_rows)
    return summary_rows


def add_ifo_metrics(summary_rows):
    """Attach the Demo->TestJitter robustness gap to each MIRACLE cell."""
    demo_success = {}
    jitter_success = {}
    for row in summary_rows:
        if row["suite"] != "miracle":
            continue
        base_key = (row["task"], row["robot"], row["algorithm"], row["encoder"])
        if row["variant"] == "Demo":
            demo_success[base_key] = row["final_success_mean"]
        elif row["variant"] == "TestJitter":
            jitter_success[base_key] = row["final_success_mean"]

    for row in summary_rows:
        if row["suite"] != "miracle":
            continue
        gap_key = (row["task"], row["robot"], row["algorithm"], row["encoder"])
        demo = demo_success.get(gap_key)
        jitter = jitter_success.get(gap_key)
        if demo is not None and jitter is not None:
            row["gap_jitter"] = demo - jitter


def feasibility_table(summary_rows, threshold):
    rows = []
    for row in summary_rows:
        if (
            row["suite"] == "miracle"
            and row["stage"] == "feasibility"
            and row["algorithm"] == "PPO"
        ):
            rows.append({
                "task": row["task"],
                "robot": row["robot"],
                "variant": row["variant"],
                "ppo_final_success_mean": row["final_success_mean"],
                "ppo_auc_mean": row["auc_mean"],
                "is_feasible": None
                if math.isnan(row["final_success_mean"])
                else row["final_success_mean"] >= threshold,
            })
    return sorted(rows, key=lambda row: (row["task"], row["robot"], row["variant"]))


def ranked(values, key):
    ranks = {}
    groups = defaultdict(list)
    for row in values:
        groups[(row["suite"], row["env_name"])].append(row)

    for _, rows in groups.items():
        ordered = sorted(
            rows,
            key=lambda row: (
                math.inf if math.isnan(row.get(key, float("nan"))) else -row[key],
                row["algorithm"],
            ),
        )
        for index, row in enumerate(ordered):
            ranks[(row["suite"], row["env_name"], row["algorithm"], row["encoder"])] = index + 1

    return ranks


def diagnostic_summary(summary_rows):
    rows = [
        {
            "suite": row["suite"],
            "env_name": row["env_name"],
            "algorithm": row["algorithm"],
            "encoder": row["encoder"],
            "n_seeds": row.get("n_seeds", 0),
            "final_success_mean": row["final_success_mean"],
            "final_success_std": row.get("final_success_std", float("nan")),
            "final_success_ci95": row.get("final_success_ci95", float("nan")),
            "auc_mean": row["auc_mean"],
            "auc_std": row.get("auc_std", float("nan")),
            "auc_ci95": row.get("auc_ci95", float("nan")),
            "max_success_mean": row.get("max_success_mean", float("nan")),
            "collapse_rate": row.get("collapse_rate", float("nan")),
        }
        for row in summary_rows
        if row["stage"] in ("gym_diagnostic", "d4rl_diagnostic")
    ]
    final_ranks = ranked(rows, "final_success_mean")
    auc_ranks = ranked(rows, "auc_mean")
    for row in rows:
        key = (row["suite"], row["env_name"], row["algorithm"], row["encoder"])
        row["rank_final"] = final_ranks[key]
        row["rank_auc"] = auc_ranks[key]
        row["average_rank"] = (row["rank_final"] + row["rank_auc"]) / 2.0
    return sorted(rows, key=lambda row: (row["suite"], row["env_name"], row["average_rank"], row["algorithm"]))


def is_missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def latex_escape(value):
    if value in (None, ""):
        return "--"
    text = str(value)
    replacements = {
        "\\": "\\textbackslash{}",
        "&": "\\&",
        "%": "\\%",
        "$": "\\$",
        "#": "\\#",
        "_": "\\_",
        "{": "\\{",
        "}": "\\}",
        "~": "\\textasciitilde{}",
        "^": "\\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


# ----------------------------------------------------------------------------
# Paper LaTeX tables.  Reproduce the manuscript's two result tables:
#   * the joint Gym/D4RL diagnostic table (one row per algorithm, a Final+AUC
#     block per environment, an overall AUC-rank column), and
#   * the MIRACLE table (overall AUC + robustness gap, per-embodiment AUC and
#     per-task AUC marginals, an overall AUC-rank column).
# Colouring considers only the reward-free IfO methods (PPO*/LAPO* are
# uncoloured references) and shades the best three per column.  Requires the
# \best, \second, \third cell-colour macros and booktabs/colortbl in the paper.
# ----------------------------------------------------------------------------

REFERENCE_ALGORITHMS = ("PPO", "LAPO")
SHADE = {1: "\\best", 2: "\\second", 3: "\\third"}

DIAG_ENV_DISPLAY = {
    "pendulum": "Pendulum (reward)",
    "pointmaze-partial": "PointMaze-partial",
    "pointmaze-full": "PointMaze-full",
    "antmaze-transfer": "AntMaze-transfer",
}

MIRACLE_ROBOTS = ["discrete", "continuous", "panda"]
MIRACLE_TASKS = ["MoveToRegion", "FixColour", "MoveToCorner", "MakeLine"]
ROBOT_ABBR = {"discrete": "Disc.", "continuous": "Cont.", "panda": "Panda"}
TASK_ABBR = {
    "MoveToRegion": "MoveReg", "MoveToCorner": "MoveCor",
    "FixColour": "FixCol", "MakeLine": "MakeLine",
}


def name_tex(algorithm):
    if algorithm == "PPO":
        return "PPO\\textsuperscript{*}"
    if algorithm == "LAPO":
        return "LAPO\\textsuperscript{*}"
    return latex_escape(algorithm)


def _shade_top3(value_by_algo, higher_is_better=True, skip_zero=False):
    """Map algo -> 1/2/3 for the best three distinct values (NaNs ignored)."""
    clean = {
        a: v for a, v in value_by_algo.items()
        if not is_missing(v) and not (skip_zero and v == 0.0)
    }
    ordered = sorted(set(clean.values()), reverse=higher_is_better)[:3]
    shades = {}
    for a, v in clean.items():
        for rank, uv in enumerate(ordered, start=1):
            if v == uv:
                shades[a] = rank
                break
    return shades


def _paint(text, algo, shades):
    rank = shades.get(algo)
    return f"{SHADE[rank]}{{{text}}}" if rank else text


def _cell_rank(per_cell, ifo_algos):
    """Mean rank (1=best, higher value better) per algo over a list of
    {algo: value} cell dicts (ties get the average rank)."""
    acc = defaultdict(list)
    for cell in per_cell:
        present = [v for a, v in cell.items() if a in ifo_algos and not is_missing(v)]
        for a in ifo_algos:
            v = cell.get(a)
            if is_missing(v):
                continue
            better = sum(1 for x in present if x > v)
            same = sum(1 for x in present if x == v)
            acc[a].append(better + (same + 1) / 2.0)
    return {a: sum(r) / len(r) for a, r in acc.items() if r}


def _ci_cell(mean_value, ci_value, precision):
    if is_missing(mean_value):
        return "--"
    if is_missing(ci_value):
        return f"${mean_value:.{precision}f}$"
    return f"${mean_value:.{precision}f}${{\\scriptsize$\\pm{abs(ci_value):.{precision}f}$}}"


def build_diagnostic_table(diagnostic_rows, title="Gym and D4RL diagnostics",
                           label="tab:diagnostic"):
    present = {r["env_name"] for r in diagnostic_rows if r.get("env_name")}
    envs = [e for e in DIAGNOSTIC_ENV_ORDER if e in present]
    envs += [e for e in sorted(present) if e not in envs]
    if not envs:
        return None
    algos = order_algorithms({r["algorithm"] for r in diagnostic_rows})
    ifo = [a for a in algos if a not in REFERENCE_ALGORITHMS]
    suite_of = {r["env_name"]: r["suite"] for r in diagnostic_rows}
    idx = {(r["env_name"], r["algorithm"]): r for r in diagnostic_rows}

    shades, auc_cells = {}, []
    for e in envs:
        is_sr = suite_of.get(e) != "gym"
        finals = {a: idx[(e, a)]["final_success_mean"] for a in ifo if (e, a) in idx}
        aucs = {a: idx[(e, a)]["auc_mean"] for a in ifo if (e, a) in idx}
        shades[(e, "final")] = _shade_top3(finals, True, skip_zero=is_sr)
        shades[(e, "auc")] = _shade_top3(aucs, True, skip_zero=is_sr)
        auc_cells.append(aucs)
    ranks = _cell_rank(auc_cells, ifo)
    rank_shades = _shade_top3(ranks, higher_is_better=False)

    def cell(env, algo, metric):
        row = idx.get((env, algo))
        if row is None:
            return "--"
        is_sr = suite_of.get(env) != "gym"
        if metric == "final":
            m, c, p = row["final_success_mean"], row.get("final_success_ci95"), (2 if is_sr else 1)
        else:
            m, c, p = row["auc_mean"], row.get("auc_ci95"), (3 if is_sr else 0)
        text = _ci_cell(m, c, p)
        return _paint(text, algo, shades[(env, metric)]) if algo in ifo else text

    def row_line(a):
        cols = []
        for e in envs:
            cols += [cell(e, a, "final"), cell(e, a, "auc")]
        if a in REFERENCE_ALGORITHMS:
            rank_txt = "--"
        else:
            rv = ranks.get(a)
            rank_txt = "--" if is_missing(rv) else _paint(f"{rv:.1f}", a, rank_shades)
        return f"{name_tex(a)} & " + " & ".join(cols) + f" & {rank_txt} \\\\"

    colspec = "l " + " ".join(["rr"] * len(envs)) + " c"
    header_groups = " & ".join(
        f"\\multicolumn{{2}}{{c}}{{{DIAG_ENV_DISPLAY.get(e, e)}}}" for e in envs)
    cmid = "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(envs)))
    subhead = []
    for e in envs:
        subhead += (["SR", "AUC"] if suite_of.get(e) != "gym" else ["Final", "AUC"])

    refs = [a for a in algos if a in REFERENCE_ALGORITHMS]
    nonref = [a for a in algos if a not in REFERENCE_ALGORITHMS]
    lines = [
        "\\begin{table*}[t]", "\\centering", "\\small",
        f"\\caption{{{title}, one row per algorithm "
        f"(mean $\\pm$ {ci_label()}\\% CI over seeds).  \\texttt{{Pendulum}} reports final "
        "episode reward; the maze environments report final success rate; AUC is "
        "the normalized area under the learning curve.  "
        "PPO\\textsuperscript{*}/LAPO\\textsuperscript{*} are dense-reward "
        "references (uncoloured); among the reward-free \\ifo methods the "
        "\\best{best}, \\second{second}, and \\third{third} per column are shaded, "
        "and Rank is the mean AUC rank across environments.}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        "& " + header_groups + " & \\\\",
        cmid,
        "Algorithm & " + " & ".join(subhead) + " & Rank \\\\",
        "\\midrule",
    ]
    lines += [row_line(a) for a in refs]
    if refs and nonref:
        lines.append("\\midrule")
    lines += [row_line(a) for a in nonref]
    lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def _miracle_seed_cis(run_rows, algos, core_tasks, display_tasks):
    """95% CI over per-seed aggregates for the MIRACLE headline columns.

    The table's aggregates are means over cells; the honest uncertainty for
    them is across seeds, so each seed is first collapsed to its own aggregate
    (mean over the same cells) and the CI is taken over those per-seed values.
    """
    rows = [r for r in run_rows or [] if r.get("suite") == "miracle"]
    if not rows:
        return None
    by_seed = defaultdict(dict)   # (algorithm, seed) -> {(task, robot, variant): row}
    seeds = defaultdict(set)
    for r in rows:
        a, s = r.get("algorithm"), r.get("seed")
        if a is None or s is None:
            continue
        by_seed[(a, s)][(r.get("task"), r.get("robot"), r.get("variant"))] = r
        seeds[a].add(s)

    def per_seed(a, cells, jitter_gap=False, metric="auc"):
        vals = []
        for s in sorted(seeds.get(a, ()), key=str):
            cell_rows = by_seed.get((a, s), {})
            xs = []
            for t, rob in cells:
                if jitter_gap:
                    d = cell_rows.get((t, rob, "Demo"))
                    j = cell_rows.get((t, rob, "TestJitter"))
                    if (d is not None and j is not None
                            and not is_missing(d.get("final_success"))
                            and not is_missing(j.get("final_success"))):
                        xs.append(d["final_success"] - j["final_success"])
                else:
                    row = cell_rows.get((t, rob, "Demo"))
                    if row is not None and not is_missing(row.get(metric)):
                        xs.append(row[metric])
            if xs:
                vals.append(mean(xs))
        return vals

    core_cells = [(t, rob) for rob in MIRACLE_ROBOTS for t in core_tasks]
    cis = {"overall": {}, "peak": {}, "gap": {}, "per_emb": {}, "per_task": {}}
    for a in algos:
        cis["overall"][a] = ci95(per_seed(a, core_cells))
        # Peak = best success the method ever reaches on a cell, before any
        # collapse.  Reported alongside AUC because reward-free methods have no
        # early-stopping signal, so final success understates what they attain.
        cis["peak"][a] = ci95(per_seed(a, core_cells, metric="max_success"))
        cis["gap"][a] = ci95(per_seed(a, core_cells, jitter_gap=True))
        cis["per_emb"][a] = {rob: ci95(per_seed(a, [(t, rob) for t in core_tasks]))
                             for rob in MIRACLE_ROBOTS}
        cis["per_task"][a] = {t: ci95(per_seed(a, [(t, rob) for rob in MIRACLE_ROBOTS]))
                              for t in display_tasks}
    return cis


def build_miracle_table(summary_rows, run_rows=None, core_tasks=None, stress_tasks=None):
    rows = [r for r in summary_rows if r["suite"] == "miracle"]
    if not rows:
        return None
    # Core tasks feed Overall AUC / Rank / per-embodiment / robustness aggregates.
    # Stress tasks (MakeLine) are shown as a separate, labelled per-task block and
    # are excluded from every headline aggregate.
    core_tasks = list(core_tasks) if core_tasks else list(CORE_TASKS_DEFAULT)
    stress_tasks = (
        list(stress_tasks) if stress_tasks is not None else list(STRESS_TASKS_DEFAULT)
    )
    # Don't double-count a task that is somehow listed as both.
    stress_tasks = [t for t in stress_tasks if t not in core_tasks]
    display_tasks = core_tasks + stress_tasks

    idx = {(r["task"], r["robot"], r["variant"], r["algorithm"]): r for r in rows}
    algos = order_algorithms({r["algorithm"] for r in rows})
    ifo = [a for a in algos if a not in REFERENCE_ALGORITHMS]

    def auc(t, rob, a, v="Demo"):
        row = idx.get((t, rob, v, a))
        return row["auc_mean"] if row else float("nan")

    def final(t, rob, a, v):
        row = idx.get((t, rob, v, a))
        return row["final_success_mean"] if row else float("nan")

    def peak_sr(t, rob, a, v="Demo"):
        row = idx.get((t, rob, v, a))
        return row["max_success_mean"] if row else float("nan")

    overall, peak, gap, per_emb, per_task = {}, {}, {}, {}, {}
    for a in algos:
        # Overall / per-embodiment / gap aggregate over CORE tasks only.
        overall[a] = mean([x for rob in MIRACLE_ROBOTS for t in core_tasks
                           for x in [auc(t, rob, a)] if not is_missing(x)])
        # Peak success attained on a cell at any point in training.  Reward-free
        # methods have no reward signal to early-stop on, so the gap between
        # peak and final is itself a result (see the stability discussion).
        peak[a] = mean([x for rob in MIRACLE_ROBOTS for t in core_tasks
                        for x in [peak_sr(t, rob, a)] if not is_missing(x)])
        per_emb[a] = {rob: mean([x for t in core_tasks for x in [auc(t, rob, a)]
                                 if not is_missing(x)]) for rob in MIRACLE_ROBOTS}
        # Per-task column is reported for every displayed task (core + stress).
        per_task[a] = {t: mean([x for rob in MIRACLE_ROBOTS for x in [auc(t, rob, a)]
                                if not is_missing(x)]) for t in display_tasks}
        gaps = []
        for rob in MIRACLE_ROBOTS:
            for t in core_tasks:
                d, j = final(t, rob, a, "Demo"), final(t, rob, a, "TestJitter")
                if not is_missing(d) and not is_missing(j):
                    gaps.append(d - j)
        gap[a] = mean(gaps) if gaps else float("nan")
    # Rank is the mean per-cell AUC rank over the CORE Demo cells only.
    demo_cells = [{a: auc(t, rob, a) for a in ifo}
                  for rob in MIRACLE_ROBOTS for t in core_tasks]
    ranks = _cell_rank(demo_cells, ifo)

    sh_overall = _shade_top3({a: overall[a] for a in ifo}, True)
    sh_peak = _shade_top3({a: peak[a] for a in ifo}, True)
    sh_gap = _shade_top3({a: gap[a] for a in ifo}, higher_is_better=False)
    sh_emb = {rob: _shade_top3({a: per_emb[a][rob] for a in ifo}, True) for rob in MIRACLE_ROBOTS}
    sh_task = {t: _shade_top3({a: per_task[a][t] for a in ifo}, True) for t in display_tasks}
    sh_rank = _shade_top3(ranks, higher_is_better=False)

    # 95% CIs across per-seed aggregates (None when run_rows are unavailable).
    cis = _miracle_seed_cis(run_rows, algos, core_tasks, display_tasks)

    def num(v, p=2):
        return "--" if is_missing(v) else f"{v:.{p}f}"

    def numci(v, c, p=2):
        text = num(v, p)
        if text == "--" or c is None or is_missing(c):
            return text
        return f"{text}{{\\scriptsize$\\pm${c:.{p}f}}}"

    def row_line(a):
        ref = a in REFERENCE_ALGORITHMS
        c = cis or {}
        cols = [
            numci(overall[a], c.get("overall", {}).get(a)),
            numci(peak[a], c.get("peak", {}).get(a)),
            numci(gap[a], c.get("gap", {}).get(a)),
        ]
        cols = [cols[0] if ref else _paint(cols[0], a, sh_overall),
                cols[1] if ref else _paint(cols[1], a, sh_peak),
                cols[2] if ref else _paint(cols[2], a, sh_gap)]
        for rob in MIRACLE_ROBOTS:
            t = numci(per_emb[a][rob], c.get("per_emb", {}).get(a, {}).get(rob))
            cols.append(t if ref else _paint(t, a, sh_emb[rob]))
        for tk in display_tasks:
            t = numci(per_task[a][tk], c.get("per_task", {}).get(a, {}).get(tk))
            cols.append(t if ref else _paint(t, a, sh_task[tk]))
        if ref:
            rank_txt = "--"
        else:
            rv = ranks.get(a)
            rank_txt = "--" if is_missing(rv) else _paint(f"{rv:.2f}", a, sh_rank)
        return f"{name_tex(a)} & " + " & ".join(cols) + f" & {rank_txt} \\\\"

    nr = len(MIRACLE_ROBOTS)
    ncore, nstress = len(core_tasks), len(stress_tasks)
    # Overall block: AUC, Peak, gap_jitter.
    n_overall = 3
    # Per-task block: core columns, then a vertical rule and the stress columns.
    task_colspec = "r" * ncore + (" | " + "r" * nstress if nstress else "")
    colspec = "l " + "r" * n_overall + " | " + "r" * nr + " | " + task_colspec + " | c"

    # Column index bookkeeping for \cmidrule groups (1-based; col 1 = Method).
    overall_lo, overall_hi = 2, 1 + n_overall
    emb_lo, emb_hi = overall_hi + 1, overall_hi + nr
    core_lo, core_hi = emb_hi + 1, emb_hi + ncore
    stress_lo, stress_hi = core_hi + 1, core_hi + nstress

    task_header = f"\\multicolumn{{{ncore}}}{{c|}}{{Per task (AUC, core)}}"
    if nstress:
        task_header += f" & \\multicolumn{{{nstress}}}{{c|}}{{Stress (excl.)}}"
    cmid = (
        f"\\cmidrule(lr){{{overall_lo}-{overall_hi}}}"
        f"\\cmidrule(lr){{{emb_lo}-{emb_hi}}}"
        f"\\cmidrule(lr){{{core_lo}-{core_hi}}}"
    )
    if nstress:
        cmid += f"\\cmidrule(lr){{{stress_lo}-{stress_hi}}}"

    refs = [a for a in algos if a in REFERENCE_ALGORITHMS]
    nonref = [a for a in algos if a not in REFERENCE_ALGORITHMS]
    lines = [
        "\\begin{table*}[t]", "\\centering", "\\small",
        "\\caption{MIRACLE main matrix: normalized AUC over the \\textsc{Demo} "
        f"cells (no controllability normalization), mean $\\pm$ {ci_label()}\\% CI over "
        "seeds (each seed first aggregated over the same cells).  "
        "\\emph{Peak} is the highest success a method reaches on a cell at any "
        "point in training, averaged over the same cells: because the protocol "
        "provides no task reward, a reward-free method has no signal to "
        "early-stop on, so Peak and AUC together separate what a method "
        "\\emph{attains} from what it \\emph{retains}.  "
        "Overall AUC, Rank, the "
        "\\textsc{Demo}$\\to$\\textsc{TestJitter} robustness gap "
        "$\\gap_{\\mathrm{jitter}}$ (lower is better), and the per-embodiment "
        "marginals are computed over the "
        f"{ncore * nr} core Demo cells ({ncore} core tasks $\\times$ {nr} "
        "embodiments) only; "
        + (
            "MakeLine is reported separately as a stress task (rightmost block) "
            "and excluded from Overall/Rank/robustness/per-embodiment aggregates.  "
            if nstress else ""
        )
        + "Among the reward-free \\ifo methods the \\best{best}, \\second{second}, "
        "and \\third{third} per column are shaded; "
        "PPO\\textsuperscript{*}/LAPO\\textsuperscript{*} are uncoloured "
        "references.}",
        "\\label{tab:miracle-ifo}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        f" & \\multicolumn{{{n_overall}}}{{c|}}{{Overall}} & "
        f"\\multicolumn{{{nr}}}{{c|}}{{Per embodiment (AUC)}} & "
        f"{task_header} & \\\\",
        cmid,
        "Method & AUC & Peak & $\\gap_{\\mathrm{jitter}}\\!\\downarrow$ & "
        + " & ".join(ROBOT_ABBR.get(r, r) for r in MIRACLE_ROBOTS) + " & "
        + " & ".join(TASK_ABBR.get(t, t) for t in display_tasks) + " & Rank \\\\",
        "\\midrule",
    ]
    lines += [row_line(a) for a in nonref]
    if refs and nonref:
        lines.append("\\midrule")
    lines += [row_line(a) for a in refs]
    lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def write_paper_tables(path, feasibility_rows, diagnostic_rows, summary_rows,
                       run_rows=None, core_tasks=None, stress_tasks=None):
    table_dir = path.parent / "paper_tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    diag = build_diagnostic_table(diagnostic_rows)
    mira = build_miracle_table(summary_rows, run_rows=run_rows,
                               core_tasks=core_tasks, stress_tasks=stress_tasks)
    inputs = [
        "% Auto-generated by scripts/collect_paper_results.py",
        "% Requires booktabs, colortbl, and \\best/\\second/\\third cell macros.",
    ]
    if diag is not None:
        (table_dir / "diagnostic_table.tex").write_text("% Auto-generated\n" + diag)
        inputs += ["\\input{paper_tables/diagnostic_table.tex}", ""]
    # Per-suite diagnostic tables alongside the combined one, so gym and d4rl can be
    # presented separately without re-deriving the combined table's shading/ranking.
    for suite, title in (("gym", "Gym diagnostics"), ("d4rl", "D4RL diagnostics")):
        rows = [r for r in diagnostic_rows if r.get("suite") == suite]
        table = build_diagnostic_table(
            rows, title=title, label=f"tab:diagnostic-{suite}") if rows else None
        if table is not None:
            (table_dir / f"{suite}_diagnostic_table.tex").write_text(
                "% Auto-generated\n" + table)
            inputs += [f"\\input{{paper_tables/{suite}_diagnostic_table.tex}}", ""]
    if mira is not None:
        (table_dir / "miracle_table.tex").write_text("% Auto-generated\n" + mira)
        inputs += ["\\input{paper_tables/miracle_table.tex}"]
    path.write_text("\n".join(inputs) + "\n")

def sorted_robots(rows):
    preferred = ["discrete", "continuous", "panda", "tiago"]
    present = {row["robot"] for row in rows if row.get("robot")}
    ordered = [robot for robot in preferred if robot in present]
    ordered.extend(sorted(present - set(ordered)))
    return ordered


def write_result_grid(out_dir, summary_rows):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping MIRACLE result grid: matplotlib unavailable ({exc}).")
        return

    rows = [
        row
        for row in summary_rows
        if row["suite"] == "miracle" and row["stage"] in ("feasibility", "ifo")
    ]
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not rows:
        fig, ax = plt.subplots(figsize=(5.0, 2.4))
        ax.text(0.5, 0.5, "No MIRACLE result rows", ha="center", va="center")
        ax.axis("off")
    else:
        panels = defaultdict(dict)
        tasks = sorted({row["task"] for row in rows if row.get("task")})
        robots = sorted_robots(rows)
        for row in rows:
            key = (row["stage"], row["algorithm"], row["variant"])
            panels[key][(row["task"], row["robot"])] = row["final_success_mean"]

        panel_items = sorted(panels.items())
        cols = min(3, max(1, len(panel_items)))
        panel_rows = math.ceil(len(panel_items) / cols)
        fig, axes = plt.subplots(
            panel_rows,
            cols,
            figsize=(4.1 * cols, 3.1 * panel_rows),
            squeeze=False,
            constrained_layout=True,
        )
        image = None
        for ax, (panel_key, values) in zip(axes.ravel(), panel_items):
            matrix = np.full((len(tasks), len(robots)), np.nan)
            for task_index, task in enumerate(tasks):
                for robot_index, robot in enumerate(robots):
                    value = values.get((task, robot), float("nan"))
                    if not is_missing(value):
                        matrix[task_index, robot_index] = value
            image = ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis")
            ax.set_xticks(range(len(robots)), labels=robots, rotation=35, ha="right")
            ax.set_yticks(range(len(tasks)), labels=tasks)
            ax.set_title(" / ".join(str(item) for item in panel_key))
            ax.set_xticks(np.arange(-0.5, len(robots), 1), minor=True)
            ax.set_yticks(np.arange(-0.5, len(tasks), 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.5)
            ax.tick_params(which="minor", bottom=False, left=False)
            for task_index in range(len(tasks)):
                for robot_index in range(len(robots)):
                    value = matrix[task_index, robot_index]
                    label = "--" if np.isnan(value) else f"{value:.2f}"
                    color = "white" if not np.isnan(value) and value < 0.55 else "black"
                    ax.text(
                        robot_index,
                        task_index,
                        label,
                        ha="center",
                        va="center",
                        color=color,
                        fontsize=8,
                    )
        for ax in axes.ravel()[len(panel_items):]:
            ax.axis("off")
        if image is not None:
            fig.colorbar(
                image,
                ax=axes.ravel().tolist(),
                fraction=0.025,
                pad=0.02,
                label="Final success",
            )

    for suffix in ("pdf", "png"):
        fig.savefig(fig_dir / f"miracle_result_grid.{suffix}", dpi=300)
    plt.close(fig)


# Shared-policy grouping for the multi-cell regimes: each group of panels trained by one
# policy gets a pastel band with a thin outline in a darker shade, and its panels a very
# light wash of the same colour. Neighbouring groups cycle through three hues.
POLICY_GROUP_COLOURS = (           # (band, outline)
    ("#d6e4f2", "#8fb0d3"),        # blue
    ("#f1e3c8", "#cfae73"),        # sand
    ("#dcefdc", "#8cc08c"),        # green
)
POLICY_GROUP_PANEL_WASH = 0.30     # share of the band colour mixed into the panel face


def _mix_with_white(hex_colour, share):
    from matplotlib.colors import to_rgb
    return tuple(1 - share * (1 - c) for c in to_rgb(hex_colour))


def draw_policy_groups(fig, axes, policy_groups, pad_in=0.075):
    """Mark each group of panels that one shared policy covers.

    policy_groups: "row" (one policy per robot: multi-task), "col" (one policy per
    column: multi-embodiment), or "all" (one policy over the grid: joint).
    The band extends `pad_in` inches past the panels, kept within 40% of the gap
    between neighbouring panels so adjacent groups never touch; nothing outside the
    panel block moves, so the figure layout is unchanged.
    """
    import matplotlib.patches as mpatches

    n_rows, n_cols = len(axes), len(axes[0])
    pos = [[ax.get_position() for ax in row] for row in axes]
    fw, fh = fig.get_figwidth(), fig.get_figheight()
    gap_x = min([pos[0][c + 1].x0 - pos[0][c].x1 for c in range(n_cols - 1)] or [1.0]) * fw
    gap_y = min([pos[r][0].y0 - pos[r + 1][0].y1 for r in range(n_rows - 1)] or [1.0]) * fh
    pad_x = min(pad_in, 0.4 * gap_x) / fw
    pad_y = min(pad_in, 0.4 * gap_y) / fh
    if policy_groups == "row":
        groups = [[(r, c) for c in range(n_cols)] for r in range(n_rows)]
    elif policy_groups == "col":
        groups = [[(r, c) for r in range(n_rows)] for c in range(n_cols)]
    elif policy_groups == "all":
        groups = [[(r, c) for r in range(n_rows) for c in range(n_cols)]]
    else:
        raise ValueError(f"unknown policy_groups {policy_groups!r}")
    for k, cells in enumerate(groups):
        band, outline = POLICY_GROUP_COLOURS[k % len(POLICY_GROUP_COLOURS)]
        x0 = min(pos[r][c].x0 for r, c in cells) - pad_x
        x1 = max(pos[r][c].x1 for r, c in cells) + pad_x
        y0 = min(pos[r][c].y0 for r, c in cells) - pad_y
        y1 = max(pos[r][c].y1 for r, c in cells) + pad_y
        fig.add_artist(mpatches.FancyBboxPatch(
            (x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.008",
            transform=fig.transFigure, facecolor=band, edgecolor=outline,
            linewidth=0.9, zorder=-1))
        for r, c in cells:
            axes[r][c].set_facecolor(_mix_with_white(band, POLICY_GROUP_PANEL_WASH))


def write_curve_grid(out_dir, eval_rows, variants=None, name="miracle_curve_grid",
                     policy_groups=None):
    """Learning-curve grid: rows=robots, cols=(variant x task).

    `policy_groups` ("row", "col", "all") marks the panels that one shared policy
    covers in the multi-cell regimes; None (single regime) draws no grouping.

    Each cell plots success rate vs interaction steps, one curve per algorithm
    (mean over seeds, with a min/max envelope when several seeds are present).
    Robots and tasks are labelled with icons; variants head their column block.

    `variants` selects and orders the variant blocks; None means every variant
    present, ordered Demo-first then ascending jitter scale. Passing a single
    variant gives the per-dose-level grid.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.lines as mlines
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping MIRACLE curve grid: matplotlib unavailable ({exc}).")
        return

    rows = [
        row
        for row in eval_rows
        if row.get("suite") == "miracle"
        and row.get("task")
        and row.get("robot")
        and row.get("variant")
    ]
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("Skipping MIRACLE curve grid: no MIRACLE eval points.")
        return

    present_variants = {row["variant"] for row in rows}
    variants = ([v for v in variants if v in present_variants] if variants
                else order_variants(present_variants))
    if not variants:
        print(f"Skipping {name}: none of the requested variants are present.")
        return
    rows = [row for row in rows if row["variant"] in variants]
    present_tasks = {row["task"] for row in rows}
    tasks = [t for t in TASK_ORDER if t in present_tasks]
    tasks += sorted(present_tasks - set(tasks))
    robots = list(reversed(sorted_robots(rows)))  # easiest robot at the bottom
    algorithms = order_algorithms({row["algorithm"] for row in rows})

    # curves[(variant, robot, task, algorithm)][seed] -> list[(step, success)]
    curves = defaultdict(lambda: defaultdict(list))
    x_max = defaultdict(lambda: 1.0)
    for row in rows:
        key = (row["variant"], row["robot"], row["task"], row["algorithm"])
        curves[key][row["seed"]].append((float(row["step"]), float(row["success"])))
        x_max[row["task"]] = max(x_max[row["task"]], float(row["step"]))

    n_rows = len(robots)
    n_tasks = len(tasks)
    n_cols = n_tasks * len(variants)
    # +1.4in for the robot-icon band, so it does not shrink with the panel count.
    fig_w = 2.4 * n_cols + 1.4
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(fig_w, 2.2 * n_rows + 1.6),
        squeeze=False,
    )

    legend_handles = {}
    for vi, variant in enumerate(variants):
        for ti, task in enumerate(tasks):
            ci = vi * n_tasks + ti
            for ri, robot in enumerate(robots):
                ax = axes[ri][ci]
                ax.set_xlim(0, x_max[task])
                # Pad y a little so flat curves at 0% / 100% sit off the
                # spines and stay visible.
                ax.set_ylim(-0.06, 1.06)
                ax.grid(True, axis="x", alpha=0.2, linewidth=0.5)
                draw_score_guides(ax)
                has_data = False
                for algorithm in algorithms:
                    seed_curves = [
                        np.array(sorted(seq)).T
                        for seq in curves.get((variant, robot, task, algorithm), {}).values()
                        if seq
                    ]
                    if not seed_curves:
                        continue
                    color = ALGORITHM_COLORS.get(algorithm)
                    union = np.array(sorted({s for steps, _ in seed_curves for s in steps}))
                    aligned = np.vstack(
                        [np.interp(union, steps, success) for steps, success in seed_curves]
                    )
                    mean_curve = _display_smooth(aligned.mean(axis=0))
                    line, = ax.plot(union, mean_curve, color=color, linewidth=1.3)
                    lo, hi = band_halfwidth(aligned)
                    if lo is not None:
                        ax.fill_between(
                            union, _display_smooth(lo), _display_smooth(hi),
                            color=line.get_color(), alpha=0.22, linewidth=0,
                        )
                    legend_handles.setdefault(algorithm, line)
                    has_data = True
                if not has_data:
                    ax.text(
                        0.5, 0.5, "no data", transform=ax.transAxes,
                        ha="center", va="center", color="#999",
                        fontsize=7, fontstyle="italic",
                    )
                ax.set_yticks([0.0, 0.5, 1.0])
                if ci == 0:
                    ax.set_yticklabels(["0", "0.5", "1"], fontsize=7)
                else:
                    # Keep the tick marks, drop the labels: the guides above are
                    # only readable if the axis agrees with them.
                    ax.set_yticklabels([])
                ax.tick_params(axis="y", length=2, width=0.5)
                if ri == n_rows - 1:
                    ticks = [0, x_max[task] / 2, x_max[task]]
                    ax.set_xticks(ticks)
                    ax.set_xticklabels([fmt_steps(t) for t in ticks], fontsize=7)
                else:
                    ax.set_xticks([])

    # Uniform, tightly-packed grid with predictable margins so a background
    # image can be overlaid afterwards.
    fig_h = 2.2 * n_rows + 1.6
    # right<1 by a visible margin: at 0.997 the last column's spine and its rightmost
    # x-tick label sat on the figure edge and were clipped in the saved PDF. The left
    # band only has to clear the robot icon + its caption, so 1.55in is enough; 1.95in
    # left a visible empty strip.
    fig.subplots_adjust(
        left=1.55 / fig_w, right=0.985, top=0.95, bottom=0.26, wspace=0.07, hspace=0.12
    )
    if policy_groups:
        draw_policy_groups(fig, axes, policy_groups)

    # Task icons as labelled column footers, robot icons as labelled row headers
    # (matching the published MIRACLE figure). The robot icons sit in the wide
    # left band, clear of the y-axis label and ticks.
    for ci in range(n_cols):
        task = tasks[ci % n_tasks]
        place_icon(fig, axes[n_rows - 1][ci], load_icon(f"task_{task}"),
                   where="bottom", target_in=0.7, pad_in=0.62, label=task)
    for ri, robot in enumerate(robots):
        place_icon(fig, axes[ri][0], load_icon(f"robot_{robot}"),
                   where="left", target_in=0.55, pad_in=0.82, label=robot.capitalize())

    # Panel-grid centre (also the Demo|TestJitter divider): centre the legend and
    # the x-label on it rather than on the whole figure.
    center_x = (axes[0][0].get_position().x0 + axes[0][n_cols - 1].get_position().x1) / 2

    for vi, variant in enumerate(variants):
        first = axes[0][vi * n_tasks].get_position()
        last = axes[0][vi * n_tasks + n_tasks - 1].get_position()
        fig.text(
            (first.x0 + last.x1) / 2, 0.965, variant,
            ha="center", va="bottom", fontsize=14, fontweight="bold",
        )

    if legend_handles:
        ordered = order_algorithms(legend_handles)
        fig.legend(
            [legend_handles[a] for a in ordered],
            [display_name(a) for a in ordered],
            loc="lower center", ncols=min(len(ordered), 6),
            frameon=False, bbox_to_anchor=(center_x, 0.01), fontsize=10,
        )
    # Axis labels sit in the gap between the panels and the icon band, so they
    # never collide with the icon titles.
    fig.supxlabel("Interaction steps", fontsize=11, x=center_x,
                  y=axes[n_rows - 1][0].get_position().y0 - 0.34 / fig_h)
    # supylabel defaults to y=0.5 (figure centre), but the axes block runs from
    # bottom=0.26 to top=0.95, so a figure-centred label sits low relative to the rows
    # it labels. Centre it on the axes block instead.
    _y0 = axes[n_rows - 1][0].get_position().y0
    _y1 = axes[0][0].get_position().y1
    fig.supylabel("Task score", fontsize=11,
                  x=axes[0][0].get_position().x0 - 0.42 / fig_w,
                  y=(_y0 + _y1) / 2)

    # One divider between consecutive variant blocks (not just the 2-variant case).
    for vi in range(1, len(variants)):
        x = (axes[0][vi * n_tasks - 1].get_position().x1
             + axes[0][vi * n_tasks].get_position().x0) / 2
        fig.add_artist(
            mlines.Line2D(
                [x, x], [0.24, 0.965], transform=fig.transFigure,
                color="0.4", linestyle="--", linewidth=1.2,
            )
        )

    for suffix in ("pdf", "png"):
        fig.savefig(fig_dir / f"{name}.{suffix}", dpi=200)
    plt.close(fig)


def write_dose_response_grid(out_dir, run_rows, name="miracle_dose_response_grid"):
    """Dose-response grid: rows=robots, cols=tasks, x=jitter scale, y=final success.

    Same layout and icons as the learning-curve grid, but each panel collapses the
    training axis and plots the robustness curve instead: one point per evaluated
    jitter level (Demo anchored at lambda=0), one line per algorithm, mean over
    seeds with a 95% CI band.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping dose-response grid: matplotlib unavailable ({exc}).")
        return

    rows = [
        row for row in run_rows
        if row.get("suite") == "miracle" and row.get("task") and row.get("robot")
        and row.get("variant") and row.get("final_success") is not None
        and not math.isnan(float(row.get("final_success", float("nan"))))
        and math.isfinite(variant_scale(row["variant"]))
    ]
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("Skipping dose-response grid: no scaled MIRACLE variants.")
        return

    present_tasks = {row["task"] for row in rows}
    tasks = [t for t in TASK_ORDER if t in present_tasks]
    tasks += sorted(present_tasks - set(tasks))
    robots = list(reversed(sorted_robots(rows)))  # easiest robot at the bottom
    algorithms = order_algorithms({row["algorithm"] for row in rows})

    # points[(robot, task, algorithm)][lambda] -> [per-seed final success]
    points = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["robot"], row["task"], row["algorithm"])
        points[key][variant_scale(row["variant"])].append(float(row["final_success"]))
    lambdas_all = sorted({lam for per in points.values() for lam in per})

    n_rows, n_cols = len(robots), len(tasks)
    fig_w = 2.6 * n_cols + 1.5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, 2.2 * n_rows + 1.6),
                             squeeze=False)

    legend_handles = {}
    for ti, task in enumerate(tasks):
        for ri, robot in enumerate(robots):
            ax = axes[ri][ti]
            ax.set_ylim(-0.06, 1.06)
            ax.set_xlim(min(lambdas_all) - 0.05, max(lambdas_all) + 0.05)
            ax.grid(True, axis="x", alpha=0.2, linewidth=0.5)
            draw_score_guides(ax)
            has_data = False
            for algorithm in algorithms:
                per_lam = points.get((robot, task, algorithm), {})
                lams = sorted(per_lam)
                if not lams:
                    continue
                means = np.array([np.mean(per_lam[l]) for l in lams])
                line, = ax.plot(lams, means, color=ALGORITHM_COLORS.get(algorithm),
                                linewidth=1.3, marker="o", markersize=2.5)
                cis = np.array([
                    ci95(per_lam[l])
                    if len(per_lam[l]) > 1 else 0.0
                    for l in lams
                ])
                ax.fill_between(lams, means - cis, means + cis,
                                color=line.get_color(), alpha=0.22, linewidth=0)
                legend_handles.setdefault(algorithm, line)
                has_data = True
            if not has_data:
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center",
                        va="center", color="#999", fontsize=7, fontstyle="italic")
            ax.set_xticks(lambdas_all)
            ax.set_xticklabels([("Demo" if l == 0 else f"{l:g}") for l in lambdas_all],
                               fontsize=6, rotation=45)
            if ti == 0:
                ax.set_yticks([0.0, 0.5, 1.0])
                ax.set_yticklabels(["0", "0.5", "1"], fontsize=7)
            else:
                ax.set_yticks([])

    # Wide left band so the robot icons sit clear of the y-axis label and ticks,
    # matching write_curve_grid.
    # Reserve a fixed ~1.2in left band for the robot icons + their labels, so a
    # narrow grid (few tasks) does not clip them.
    fig_h = 2.2 * n_rows + 1.6
    fig.subplots_adjust(left=1.62 / fig_w, right=0.985, top=0.94,
                        bottom=0.32, wspace=0.07, hspace=0.20)
    for ti, task in enumerate(tasks):
        place_icon(fig, axes[n_rows - 1][ti], load_icon(f"task_{task}"),
                   where="bottom", target_in=0.7, pad_in=0.86, label=task)
    for ri, robot in enumerate(robots):
        place_icon(fig, axes[ri][0], load_icon(f"robot_{robot}"),
                   where="left", target_in=0.55, pad_in=0.82, label=robot.capitalize())

    center_x = (axes[0][0].get_position().x0 + axes[0][n_cols - 1].get_position().x1) / 2
    if legend_handles:
        ordered = order_algorithms(legend_handles)
        fig.legend(
            [legend_handles[a] for a in ordered], [display_name(a) for a in ordered],
            loc="lower center", ncols=min(len(ordered), 6), frameon=False,
            bbox_to_anchor=(center_x, 0.01), fontsize=10,
        )
    fig.supxlabel("Reset-jitter scale $\lambda$", fontsize=11, x=center_x,
                  y=axes[n_rows - 1][0].get_position().y0 - 0.55 / fig_h)
    _y0 = axes[n_rows - 1][0].get_position().y0
    _y1 = axes[0][0].get_position().y1
    fig.supylabel("Final task score", fontsize=11,
                  x=axes[0][0].get_position().x0 - 0.42 / fig_w,
                  y=(_y0 + _y1) / 2)

    for suffix in ("pdf", "png"):
        fig.savefig(fig_dir / f"{name}.{suffix}", dpi=200)
    plt.close(fig)


def write_diagnostic_curve_grid(out_dir, eval_rows, run_rows,
                                suites=("gym", "d4rl"), name="diagnostic_curve_grid"):
    """Diagnostic curve row: one panel per env in `suites`, one curve per algorithm.

    Same cell format as a single row of the MIRACLE grid (score vs interaction
    steps, mean over seeds with a min/max envelope), panels spaced apart in a
    single row. Each panel's y-axis is auto-scaled to its own data, since gym
    reports episode reward while d4rl reports 0-1 success. A panel is always
    drawn for every env in the protocol; envs with no results yet show an empty
    "no data" panel. Pass a single suite for a per-suite figure.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping diagnostic curve grid: matplotlib unavailable ({exc}).")
        return

    # Expected panels come from the jobs (run_rows), so a missing env still
    # gets a "no data" panel; curves come from completed eval points.
    eval_diag = [
        row
        for row in eval_rows
        if row.get("suite") in suites and row.get("env_name")
    ]
    run_diag = [
        row
        for row in run_rows
        if row.get("suite") in suites and row.get("env_name")
    ]
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not run_diag:
        print(f"Skipping {name}: no {'/'.join(suites)} jobs.")
        return

    order = {name: i for i, name in enumerate(DIAGNOSTIC_ENV_ORDER)}
    envs = sorted(
        {row["env_name"] for row in run_diag},
        key=lambda e: (order.get(e, len(order)), e),
    )
    suite_of = {row["env_name"]: row["suite"] for row in run_diag}
    # Diagnostic figures use only algorithms present in the enabled source stages.
    algorithms = order_algorithms({row["algorithm"] for row in run_diag})

    # curves[(env, algorithm)][seed] -> list[(step, success)]
    curves = defaultdict(lambda: defaultdict(list))
    # Seed each panel's x-range with the env's interaction budget so empty
    # panels still show a sensible axis.
    x_max = defaultdict(lambda: 1.0)
    for row in run_diag:
        budget = row.get("interaction_budget")
        if budget:
            x_max[row["env_name"]] = max(x_max[row["env_name"]], float(budget))
    for row in eval_diag:
        curves[(row["env_name"], row["algorithm"])][row["seed"]].append(
            (float(row["step"]), float(row["success"]))
        )
        x_max[row["env_name"]] = max(x_max[row["env_name"]], float(row["step"]))

    n = n_panels = len(envs)
    # Panel size is fixed so every suite's cells match; narrow figures get a
    # taller legend block rather than wider cells.
    # A narrow figure wraps the legend onto several rows; add height for them so
    # the env-icon caption never lands inside the legend block.
    # Legend geometry drives both the width and the height, so resolve it before the
    # figure exists. A legend entry needs roughly 1.15in (line sample + label), so the
    # number that fits on one row follows from the figure width -- forcing them all onto
    # one row clipped the outer entries on the narrow single-panel figure, and capping
    # the row at a constant wrapped the wide one. A single panel is widened to 7.5in so
    # ten algorithms take two rows rather than five.
    _n_algos = len(order_algorithms({r["algorithm"] for r in run_diag}))
    # One panel width is 3.6in regardless of panel count, so a single-panel suite (gym)
    # renders at the same per-panel size as one panel of a multi-panel suite (d4rl).
    # A previous version widened n<2 to 7.5in to fit the legend on two rows; that made
    # the gym axes twice as wide as any d4rl axes and the curves read as stretched.
    # The legend now wraps to more rows instead, which costs height, not aspect ratio.
    fig_w = 3.6 * n + 1.0
    # ~1.02in per entry (line sample + the widest label, "OSMODICE") measured at
    # fontsize 10; at 1.15 the ten-algorithm legend lost exactly one entry to a
    # second row on the three-panel figure. Reserve a wider left margin on narrow
    # figures: the y-tick labels ("-1750") need room that a 3.6in panel does not
    # otherwise leave, and 4 entries do not fit across a single-panel figure.
    _margin = 0.4 if fig_w > 6.0 else 1.1
    _per_row = max(2, int((fig_w - _margin) / 1.02))
    _legend_cols = max(2, min(_n_algos, _per_row))
    _legend_rows = max(1, -(-_n_algos // _legend_cols))
    fig, axes = plt.subplots(1, n, figsize=(fig_w, 4.7 + 0.42 * (_legend_rows - 1)),
                             squeeze=False)
    axes = axes[0]

    legend_handles = {}
    for ci, env in enumerate(envs):
        ax = axes[ci]
        ax.set_xlim(0, x_max[env])
        ax.grid(True, alpha=0.2, linewidth=0.5)
        y_lo, y_hi = [], []
        has_data = False
        for algorithm in algorithms:
            seed_curves = [
                np.array(sorted(seq)).T
                for seq in curves.get((env, algorithm), {}).values()
                if seq
            ]
            if not seed_curves:
                continue
            color = ALGORITHM_COLORS.get(algorithm)
            union = np.array(sorted({s for steps, _ in seed_curves for s in steps}))
            aligned = np.vstack(
                [np.interp(union, steps, success) for steps, success in seed_curves]
            )
            mean_curve = aligned.mean(axis=0)
            line, = ax.plot(union, mean_curve, color=color, linewidth=1.4)
            n = aligned.shape[0]
            if n > 1:
                lo, hi = band_halfwidth(aligned)
                ax.fill_between(
                    union, lo, hi,
                    color=line.get_color(), alpha=0.22, linewidth=0,
                )
                y_lo.append(float(lo.min()))
                y_hi.append(float(hi.max()))
            else:
                y_lo.append(float(mean_curve.min()))
                y_hi.append(float(mean_curve.max()))
            legend_handles.setdefault(algorithm, line)
            has_data = True
        if has_data:
            lo, hi = min(y_lo), max(y_hi)
            pad = 0.06 * (hi - lo if hi > lo else 1.0)
            ax.set_ylim(lo - pad, hi + pad)
        else:
            ax.set_ylim(-0.06, 1.06)
            ax.text(
                0.5, 0.5, "no data", transform=ax.transAxes,
                ha="center", va="center", color="#999",
                fontsize=8, fontstyle="italic",
            )
        suite = suite_of.get(env, "")
        ylab = "Episode reward" if suite == "gym" else "Task score"
        ax.set_ylabel(ylab, fontsize=8)
        ticks = [0, x_max[env] / 2, x_max[env]]
        ax.set_xticks(ticks)
        ax.set_xticklabels([fmt_steps(t) for t in ticks], fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        good = TASK_GOOD.get(env)
        if good is not None and has_data:
            lo, hi = ax.get_ylim()
            if lo <= good <= hi:
                ax.axhline(good, color="#444", linestyle="--", linewidth=0.8, alpha=0.6)

    # Single row, panels spaced apart; reserve room at the bottom for the env
    # icon footers, the xlabel, and the legend.
    # Room below the panels for: x-label, env icon + caption, then the legend.
    fig.subplots_adjust(left=0.06 + 0.10 / n, right=0.99, top=0.93,
                        bottom=0.47, wspace=0.32)

    # Centre the legend and x-label on the panel row (below the gap between the
    # two middle panels) rather than on the whole figure.
    center_x = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2

    # Env icons as labelled footers in place of panel titles.
    for ci, env in enumerate(envs):
        place_icon(fig, axes[ci], load_icon(f"env_{env}"),
                   where="bottom", target_in=0.6, pad_in=0.62, label=DIAGNOSTIC_LABEL.get(env, env))

    if legend_handles:
        ordered = order_algorithms(legend_handles)
        fig.legend(
            [legend_handles[a] for a in ordered],
            [display_name(a) for a in ordered],
            loc="lower center", ncols=_legend_cols, frameon=False,
            bbox_to_anchor=(center_x, 0.005),
            # shrink when the row is dense so the outer entries keep their margin
            fontsize=(8 if _legend_cols > 8 else 9),
        )
    fig.supxlabel("Interaction steps", fontsize=10, x=center_x,
                  y=axes[0].get_position().y0 - 0.34 / fig.get_figheight())

    for suffix in ("pdf", "png"):
        fig.savefig(fig_dir / f"{name}.{suffix}", dpi=200)
    plt.close(fig)


def _canonical_variant(variant):
    """Map a dose-response scale variant to its nominal name at scale 1.0.

    `run_job.py::apply_eval_variants` mints `<base>_s<scale>` with %g formatting, so 1.0
    becomes `TestJitter_s1`. Scale 1.0 is the nominal variant, so the two names denote the
    same distribution. Mirrors make_paper_testjitter_table.py::canonical_variant.
    """
    if isinstance(variant, str):
        for suffix in ("_s1", "_s1.0"):
            if variant.endswith(suffix):
                return variant[: -len(suffix)]
    return variant


def print_stage_sanity(run_rows, summary_rows, expected_seeds):
    """Per-stage coverage report: cells, cells with all seeds, missing runs."""
    by_stage_cells = defaultdict(int)
    by_stage_full = defaultdict(int)
    for row in summary_rows:
        stage = row.get("stage")
        by_stage_cells[stage] += 1
        if expected_seeds and row.get("n_seeds", 0) >= expected_seeds:
            by_stage_full[stage] += 1
    # A run is only genuinely missing if no ALIAS of its variant completed either.
    # `--eval_scales` REPLACES the eval list, so a stage launched with the dose-response
    # ladder never scores the bare `TestJitter` variant -- it scores `TestJitter_s1`,
    # which is the same distribution by definition (miracle_gym.py:122, "jitter_scale
    # scales every jitter bound; absent or 1.0 = nominal variant"). Counting those bare
    # rows as missing overstated the gap by 300 runs and would give a reviewer a
    # coverage number the data does not support.
    def _cell(row, variant=None):
        return (row.get("stage"), row.get("task"), row.get("robot"),
                row.get("algorithm"), str(row.get("seed")),
                _canonical_variant(variant if variant is not None else row.get("variant")))

    completed_cells = {_cell(r) for r in run_rows if r.get("completed")}
    by_stage_missing = defaultdict(int)
    unresolved = []
    for row in run_rows:
        if row.get("completed"):
            continue
        if _cell(row) in completed_cells:
            continue          # an equivalent variant completed; not a missing run
        by_stage_missing[row.get("stage")] += 1
        unresolved.append(row)

    stages = sorted(set(by_stage_cells) | set(by_stage_missing))
    print(f"Per-stage coverage (expected seeds = {expected_seeds}):")
    for stage in stages:
        print(
            f"  {stage}: {by_stage_cells.get(stage, 0)} cells, "
            f"{by_stage_full.get(stage, 0)} with all seeds, "
            f"{by_stage_missing.get(stage, 0)} missing runs"
        )


def main():
    args = parse_args()
    protocol = load_yaml(Path(args.protocol))
    jobs = load_jobs(Path(args.jobs_file))
    base_dir = Path(args.base_dir)
    set_ci_level(args.ci_level)
    set_band_mode(args.band)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_roles = protocol.get("task_roles", {}) or {}
    core_tasks = task_roles.get("core_tasks") or CORE_TASKS_DEFAULT
    stress_tasks = task_roles.get("stress_tasks")
    if stress_tasks is None:
        stress_tasks = STRESS_TASKS_DEFAULT
    expected_seeds = len(protocol.get("seed_values") or [])

    threshold = threshold_from_protocol(protocol)
    eval_rows, run_rows, missing_rows = collect_rows(jobs, base_dir, threshold, run_tag=args.run_tag)
    summary_rows = summarize_cells(run_rows, threshold)
    feasibility_rows = feasibility_table(summary_rows, threshold)
    diagnostic_rows = diagnostic_summary(summary_rows)

    write_csv(out_dir / "eval_points.csv", eval_rows, JOB_FIELDS + ["step", "success", "result_file"])
    write_csv(out_dir / "runs.csv", run_rows, JOB_FIELDS + RUN_METRIC_FIELDS)
    write_csv(out_dir / "cell_summary.csv", summary_rows, SUMMARY_FIELDS)
    write_csv(
        out_dir / "feasibility_table.csv",
        feasibility_rows,
        ["task", "robot", "variant", "ppo_final_success_mean", "ppo_auc_mean", "is_feasible"],
    )
    write_csv(
        out_dir / "diagnostic_summary.csv",
        diagnostic_rows,
        [
            "suite", "env_name", "algorithm", "encoder", "n_seeds",
            "final_success_mean", "final_success_std", "final_success_ci95",
            "auc_mean", "auc_std", "auc_ci95",
            "max_success_mean", "collapse_rate",
            "rank_final", "rank_auc", "average_rank",
        ],
    )
    write_csv(
        out_dir / "missing_runs.csv",
        missing_rows,
        JOB_FIELDS + ["expected_result_file", "error"],
    )
    write_paper_tables(
        out_dir / "paper_tables.tex", feasibility_rows, diagnostic_rows, summary_rows,
        run_rows=run_rows, core_tasks=core_tasks, stress_tasks=stress_tasks,
    )
    # The benchmark grid is the three embodiments of the published matrix. `pointmass`
    # is the sim-to-real proxy body (stage "pointmass"), not a benchmark embodiment, so
    # it must not appear as a fourth row in the main-grid figures -- sorted_robots would
    # otherwise append it automatically.
    def _benchmark_only(rows):
        return [r for r in rows if r.get("stage") != "pointmass"]

    grid_summary, grid_eval, grid_run = (_benchmark_only(summary_rows),
                                         _benchmark_only(eval_rows),
                                         _benchmark_only(run_rows))
    write_result_grid(out_dir, grid_summary)
    # One grid per jitter level. A single combined grid over every scale is too
    # wide to read (tasks x scales columns), so it is not produced: the
    # dose-response grid is the cross-scale view.
    miracle_variants = order_variants({
        row["variant"] for row in grid_eval
        if row.get("suite") == "miracle" and row.get("variant")
    })
    for variant in miracle_variants:
        write_curve_grid(out_dir, grid_eval, variants=[variant],
                         name=f"miracle_curve_grid_{variant}")
    write_dose_response_grid(out_dir, grid_run)
    write_diagnostic_curve_grid(out_dir, eval_rows, run_rows)
    for suite in ("gym", "d4rl"):
        write_diagnostic_curve_grid(out_dir, eval_rows, run_rows, suites=(suite,),
                                    name=f"{suite}_diagnostic_curves")

    print(f"Wrote results to {out_dir}")
    # `missing_rows` counts result files that were absent; some of those cells were
    # nevertheless scored under an equivalent variant name (see _canonical_variant), so
    # report both numbers rather than one that contradicts the per-stage report below.
    _completed = {(r.get("stage"), r.get("task"), r.get("robot"), r.get("algorithm"),
                   str(r.get("seed")), _canonical_variant(r.get("variant")))
                  for r in run_rows if r.get("completed")}
    _unresolved = [r for r in missing_rows
                   if (r.get("stage"), r.get("task"), r.get("robot"), r.get("algorithm"),
                       str(r.get("seed")), _canonical_variant(r.get("variant")))
                   not in _completed]
    print(f"Runs: {len(run_rows)}; result files absent: {len(missing_rows)}; "
          f"genuinely uncovered cells: {len(_unresolved)}")
    print_stage_sanity(run_rows, summary_rows, expected_seeds)


if __name__ == "__main__":
    main()
