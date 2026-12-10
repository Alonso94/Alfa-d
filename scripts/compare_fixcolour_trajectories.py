#!/usr/bin/env python
"""Evaluate FixColour PPO in pointmass sim and compare with real trial plots.

The pointmass evaluation records the same newest-frame entity-state sequence as
the real-world ``record_trials`` path. Real runs made before numeric
``*.states.npz`` sidecars existed are compared as side-by-side raster plots;
newer runs additionally get a coordinate-level sim/real overlay.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/handoff/FixColour_PPO_Demo_seed0.best.pt",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--algorithm", default="PPO")
    parser.add_argument("--encoder", default=None,
                        help="default: attention_sum for GAIFO/LAPO/LABCO (IDM-style), "
                             "attention_conditioning otherwise -- must match training")
    parser.add_argument("--num-rollouts", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument(
        "--sim-step-scales", default="0.1,0.03",
        help="comma-separated PointMassRobot.STEP_SCALE values to evaluate",
    )
    parser.add_argument(
        "--control-regime", choices=["attractor", "position", "velocity"],
        default="attractor",
        help="PointMassRobot.CONTROL_REGIME for the sim rollout -- must match what "
             "the checkpoint was trained under (attractor: checkpoints/handoff/; "
             "position: checkpoints/handover_position/)",
    )
    parser.add_argument(
        "--entity-record",
        default=("benchmark_results/real_world/single/realrobot/FixColour/Demo/"
                 "PPO/attention_conditioning/eval_Demo/0.trials.jsonl"),
        help="JSONL record used for FixColour entity labels",
    )
    parser.add_argument(
        "--real-run", action="append", default=[], metavar="LABEL=PLOT_DIR",
        help="real trajectory plot directory; repeat for 0.1 and 0.03 runs",
    )
    parser.add_argument(
        "--real-trials", action="append", default=[], metavar="LABEL=JSONL",
        help="matching real JSONL, used for scores and reset-state differences",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark_results/trajectory_comparisons/FixColour/PPO_seed0",
    )
    return parser.parse_args()


def _labelled_paths(values):
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"expected LABEL=PATH, got {value!r}")
        label, path = value.split("=", 1)
        result[label] = Path(path)
    return result


def _read_trials(path):
    if not path or not Path(path).is_file():
        return []
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _entity_metadata(path, num_entities):
    trials = _read_trials(path)
    if trials:
        first = trials[0]
        names = first.get("entity_names") or []
        types = first.get("entity_types") or []
        robot_index = first.get("robot_entity_index", num_entities - 1)
        if len(names) == num_entities and len(types) == num_entities:
            return names, types, int(robot_index)
    return ([f"entity_{index}" for index in range(num_entities)],
            [""] * num_entities, num_entities - 1)


def _plot_trajectory(states, names, types, robot_index, score, title, path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 7), constrained_layout=True)
    colours = plt.get_cmap("tab10")
    for index, (name, entity_type) in enumerate(zip(names, types)):
        xy = states[:, index, :2]
        xy = xy[np.all(np.isfinite(xy), axis=1)]
        if not len(xy):
            continue
        is_robot = index == robot_index
        colour = "black" if is_robot else colours(index % 10)
        if "goal" in entity_type.lower():
            ax.scatter(xy[0, 0], xy[0, 1], marker="D", s=90,
                       facecolors="none", edgecolors=[colour], linewidths=2,
                       label=f"{name} (goal)")
            continue
        ax.plot(xy[:, 0], xy[:, 1], color=colour,
                linewidth=2.8 if is_robot else 2.0,
                linestyle="--" if is_robot else "-",
                label=f"{name} (robot)" if is_robot else name)
        ax.scatter(*xy[0], color=colour, marker="o", s=45,
                   edgecolors="white", linewidths=0.8, zorder=4)
        ax.scatter(*xy[-1], color=colour, marker="X", s=75,
                   edgecolors="white", linewidths=0.8, zorder=4)
    ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05),
           xlabel="MIRACLE x (normalized arena coordinates)",
           ylabel="MIRACLE y (normalized arena coordinates)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.6, alpha=0.35)
    ax.set_title(f"{title}\nscore={score:.3f} · ○ start · × end")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_numeric_overlay(sim_states, real_states, names, types, robot_index,
                          label, rollout_index, path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    colours = plt.get_cmap("tab10")
    for index, (name, entity_type) in enumerate(zip(names, types)):
        sim_xy = sim_states[:, index, :2]
        real_xy = real_states[:, index, :2]
        colour = "black" if index == robot_index else colours(index % 10)
        if "goal" in entity_type.lower():
            ax.scatter(*real_xy[0], marker="D", s=80, facecolors="none",
                       edgecolors=[colour], linewidths=2, label=f"{name} (goal)")
            continue
        ax.plot(sim_xy[:, 0], sim_xy[:, 1], color=colour, linewidth=2,
                alpha=0.8, label=name)
        ax.plot(real_xy[:, 0], real_xy[:, 1], color=colour, linewidth=2,
                linestyle="--", alpha=0.95)
    style_handles = [
        Line2D([0], [0], color="0.2", linewidth=2, label="pointmass sim"),
        Line2D([0], [0], color="0.2", linewidth=2, linestyle="--",
               label=f"real robot ({label})"),
    ]
    entity_handles, entity_labels = ax.get_legend_handles_labels()
    ax.legend(style_handles + entity_handles,
              [handle.get_label() for handle in style_handles] + entity_labels,
              loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05),
           xlabel="MIRACLE x (normalized arena coordinates)",
           ylabel="MIRACLE y (normalized arena coordinates)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.6, alpha=0.35)
    ax.set_title(f"FixColour PPO seed 0 · rollout {rollout_index} · sim vs {label}")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _comparison_panel(sim_plots, real_plots, rollout_index, path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    columns = [*sim_plots, *real_plots]
    fig, axes = plt.subplots(1, len(columns), figsize=(9 * len(columns), 7.5),
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for axis, (label, image_path) in zip(axes, columns):
        axis.imshow(plt.imread(image_path))
        axis.set_title(label, fontsize=15)
        axis.axis("off")
    fig.suptitle(f"FixColour · PPO seed 0 · rollout {rollout_index}", fontsize=18)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _overview_panel(label, plot_dir, num_rollouts, path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    paths = [plot_dir / f"trial_{index:03d}.png" for index in range(num_rollouts)]
    paths = [plot_path for plot_path in paths if plot_path.is_file()]
    if not paths:
        return
    columns = 2
    rows = int(np.ceil(len(paths) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(18, 7 * rows),
                             constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for index, (axis, image_path) in enumerate(zip(axes, paths)):
        axis.imshow(plt.imread(image_path))
        axis.set_title(f"trial {index}")
        axis.axis("off")
    for axis in axes[len(paths):]:
        axis.axis("off")
    fig.suptitle(f"FixColour · PPO seed 0 · real robot step scale {label}", fontsize=20)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def _archive_real_inputs(output_dir, real_runs, real_trial_paths):
    """Copy overwrite-prone real results into this comparison's provenance tree."""
    archived_runs = {}
    archived_trials = {}
    for label, plot_dir in real_runs.items():
        destination = output_dir / f"real_step_scale_{label}"
        destination.mkdir(parents=True, exist_ok=True)
        for source in sorted(plot_dir.glob("trial_*.png")):
            shutil.copy2(source, destination / source.name)
        for source in sorted(plot_dir.glob("trial_*.states.npz")):
            shutil.copy2(source, destination / source.name)
        trial_path = real_trial_paths.get(label)
        if trial_path and trial_path.is_file():
            archived_trial_path = destination / "trials.jsonl"
            shutil.copy2(trial_path, archived_trial_path)
            archived_trials[label] = archived_trial_path
            for sibling_name in ("0.metadata.json", "0.npy"):
                sibling = trial_path.parent / sibling_name
                if sibling.is_file():
                    shutil.copy2(sibling, destination / sibling_name)
        archived_runs[label] = destination
    return archived_runs, archived_trials


def _evaluate_pointmass(args, output_dir, step_scale):
    import wandb
    import alfa_d
    from miracle import ENV_CONFIGS
    from miracle.entities.robots.pointmass_robot import PointMassRobot

    PointMassRobot.STEP_SCALE = float(step_scale)
    PointMassRobot.CONTROL_REGIME = args.control_regime

    protocol = {
        "eval_variant": ["Demo"],
        "interaction_budget": 1,
        "eval_interval": 1,
        "num_evaluations": args.num_rollouts,
    }
    # Mirror run_realworld.default_encoder exactly -- guessing here silently
    # builds the wrong network width and the checkpoint fails to strict-load.
    from run_realworld import default_encoder
    encoder = args.encoder or default_encoder(args.algorithm)
    agent = alfa_d.MiracleAgent(
        tasks=["FixColour"], robot_types=["pointmass"], seed=args.seed,
        encoder=encoder, mode="single", num_envs=args.num_rollouts,
        use_wandb=False, reward_mode="none", dense_reward=True,
        canonicalize_robot=True, benchmark_protocol_override=protocol,
    )
    algorithm = alfa_d.ALGORITHMS[args.algorithm.upper()](agent)
    agent.load_policy(args.checkpoint, strict=True)
    algorithm.eval()
    agent._eval_deterministic = True

    options = {
        "task_name": "FixColour",
        "robot_type": "pointmass",
        "variant_config": ENV_CONFIGS["FixColour"]["variants"]["Demo"],
    }
    try:
        obs, infos = agent.env.reset(options=options, seed=agent.env.eval_seeds(0))
        initial = np.asarray(obs["observation"])[:, -1]
        traces = [[initial[index].copy()] for index in range(args.num_rollouts)]
        action_traces = [[] for _ in range(args.num_rollouts)]
        scores = np.full(args.num_rollouts, -1000.0, dtype=np.float32)
        done = np.zeros(args.num_rollouts, dtype=bool)
        steps = 0
        while not np.all(done) and steps < args.max_steps:
            actions = np.asarray(agent(obs, infos))
            next_obs, _, terminated, truncated, infos = agent.env.step(actions)
            raw_scores = np.asarray(infos["raw_eval_score"], dtype=float)
            scores = np.maximum(scores, raw_scores)
            newest = np.asarray(next_obs["observation"])[:, -1]
            active = ~done
            for index in np.flatnonzero(active):
                traces[index].append(newest[index].copy())
                action_traces[index].append(actions[index].copy())
            done |= np.asarray(terminated) | np.asarray(truncated)
            obs = next_obs
            steps += 1
    finally:
        agent._eval_deterministic = False
        agent.env.close()
        wandb.finish()

    traces = [np.asarray(trace, dtype=np.float32) for trace in traces]
    actions = [np.asarray(trace, dtype=np.float32) for trace in action_traces]
    names, types, robot_index = _entity_metadata(args.entity_record, traces[0].shape[1])
    scale_label = f"{step_scale:g}"
    sim_dir = output_dir / f"pointmass_step_scale_{scale_label}"
    plot_paths = []
    for index, (states, rollout_actions, score) in enumerate(zip(traces, actions, scores)):
        data_path = sim_dir / f"rollout_{index:03d}.states.npz"
        data_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            data_path, states=states, actions=rollout_actions,
            entity_names=np.asarray(names), entity_types=np.asarray(types),
            robot_entity_index=np.asarray(robot_index, dtype=np.int64),
            score=np.asarray(score, dtype=np.float32),
        )
        plot_path = sim_dir / f"rollout_{index:03d}.png"
        _plot_trajectory(states, names, types, robot_index, float(score),
                         f"FixColour · pointmass scale {scale_label} · PPO seed {args.seed} · "
                         f"rollout {index}",
                         plot_path)
        plot_paths.append(plot_path)
    return traces, scores, names, types, robot_index, plot_paths


def main():
    args = parse_args()
    os.chdir(ROOT)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    real_runs = _labelled_paths(args.real_run)
    real_trial_paths = _labelled_paths(args.real_trials)
    real_runs, real_trial_paths = _archive_real_inputs(
        output_dir, real_runs, real_trial_paths)

    sim_scales = [float(value) for value in args.sim_step_scales.split(",") if value.strip()]
    sim_runs = {}
    for step_scale in sim_scales:
        label = f"{step_scale:g}"
        sim_runs[label] = _evaluate_pointmass(args, output_dir, step_scale)
    reference_label = f"{sim_scales[0]:g}"
    traces, scores, names, types, robot_index, sim_plots = sim_runs[reference_label]

    summary = {
        "task": "FixColour",
        "algorithm": args.algorithm.upper(),
        "seed": args.seed,
        "checkpoint": args.checkpoint,
        "sim_runs": {
            label: {
                "scores": [float(value) for value in run[1]],
                "mean_score": float(np.mean(run[1])),
            }
            for label, run in sim_runs.items()
        },
        "real_runs": {},
    }
    comparison_dir = output_dir / "comparisons"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    for label, real_dir in real_runs.items():
        _overview_panel(
            label, real_dir, args.num_rollouts,
            comparison_dir / f"overview_real_step_scale_{label}.png")
    for index in range(args.num_rollouts):
        simulation_plots = [
            (f"pointmass simulation · step scale {label}", run[5][index])
            for label, run in sim_runs.items()
        ]
        available = []
        for label, real_dir in real_runs.items():
            real_plot = real_dir / f"trial_{index:03d}.png"
            if not real_plot.is_file():
                continue
            available.append((f"real robot · step scale {label}", real_plot))
            state_path = real_plot.with_suffix(".states.npz")
            if state_path.is_file():
                real_states = np.load(state_path)["states"]
                matching_traces = sim_runs.get(label, sim_runs[reference_label])[0]
                _plot_numeric_overlay(
                    matching_traces[index], real_states, names, types, robot_index,
                    label, index,
                    comparison_dir / f"overlay_{label}_rollout_{index:03d}.png")
        if available:
            _comparison_panel(
                simulation_plots, available, index,
                comparison_dir / f"rollout_{index:03d}.png")

    for label, trial_path in real_trial_paths.items():
        real_trials = _read_trials(trial_path)[:args.num_rollouts]
        run_summary = {
            "num_trials": len(real_trials),
            "scores": [trial.get("score_ever_max") for trial in real_trials],
            "numeric_trajectories_available": False,
        }
        reset_errors = []
        for index, trial in enumerate(real_trials):
            real_reset = np.asarray(trial.get("achieved_reset_state"), dtype=float)
            if real_reset.shape == traces[index][0].shape:
                per_entity = np.linalg.norm(traces[index][0, :, :2] - real_reset[:, :2], axis=1)
                reset_errors.append(float(np.mean(per_entity)))
            state_path = trial.get("trajectory_states")
            if state_path and Path(state_path).is_file():
                run_summary["numeric_trajectories_available"] = True
        if reset_errors:
            run_summary["mean_reset_xy_error_norm"] = float(np.mean(reset_errors))
            run_summary["mean_reset_xy_error_mm"] = float(np.mean(reset_errors) * 275.0)
        summary["real_runs"][label] = run_summary

    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"comparison artifacts: {output_dir}")


if __name__ == "__main__":
    main()
