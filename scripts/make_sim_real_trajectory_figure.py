#!/usr/bin/env python
"""Simulated and physical trajectories for every method, per task.

The proxy-fidelity claim in the physical section is a number (per-step agreement in
millimetres). This renders the evidence behind it: for each method, the deterministic
simulated rollout drawn over the recorded hardware trials of the matching checkpoint.
Recorded trials are read from the trajectory sidecars, so only the simulated rollouts
are computed here -- no hardware is involved.

A sim-to-real gap is only interpretable beside the spread between repeated physical
trials of the same checkpoint, so ``--paper`` also reports that spread, computed over the
same steps as the gap, and renders all requested tasks as rows of one print-sized figure.

    uv run python scripts/make_sim_real_trajectory_figure.py --task MoveToRegion
    uv run python scripts/make_sim_real_trajectory_figure.py --task FixColour
    uv run python scripts/make_sim_real_trajectory_figure.py --paper \
        --task MoveToRegion FixColour --out artifacts/results/miracle_paper/figures/sim_real_trajectories_main.pdf
"""
import argparse, glob, itertools, re, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))

ALGOS = ["PPO", "LAPO", "LABCO", "GAIFO", "SMODICE"]
REWARD_AVAILABLE = {"PPO", "LAPO"}
# Simulated episode length per task; MoveToRegion auto-resets at 40, and running past
# that splices a second episode onto the trace.
STEPS = {"FixColour": 50, "MoveToRegion": 40}
REAL = "benchmark_results/real_world/single/realrobot"
HALF_MM = 275.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", nargs="+", default=["FixColour"], choices=list(STEPS))
    p.add_argument("--stage", default="Demo")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--real", default=REAL, help="root of the recorded real-robot result tree")
    p.add_argument("--paper", action="store_true",
                   help="one print-sized figure, a row per task, with physical spread")
    p.add_argument("--out", default=None)
    return p.parse_args()


def sim_rollout(task, algo, ckpt, seed, steps):
    import wandb, alfa_d
    from miracle import ENV_CONFIGS
    from miracle.entities.robots.pointmass_robot import PointMassRobot
    from run_realworld import default_encoder
    PointMassRobot.CONTROL_REGIME = "attractor"; PointMassRobot.STEP_SCALE = 0.10
    proto = {"eval_variant": ["Demo"], "interaction_budget": 1, "eval_interval": 1,
             "num_evaluations": 1}
    ag = alfa_d.MiracleAgent(tasks=[task], robot_types=["pointmass"], seed=seed,
        encoder=default_encoder(algo), mode="single", num_envs=1, use_wandb=False,
        reward_mode="none", dense_reward=True, canonicalize_robot=True,
        benchmark_protocol_override=proto)
    alg = alfa_d.ALGORITHMS[algo](ag); ag.load_policy(ckpt, strict=True)
    alg.eval(); ag._eval_deterministic = True
    obs, info = ag.env.reset(options={"task_name": task, "robot_type": "pointmass",
        "variant_config": ENV_CONFIGS[task]["variants"]["Demo"]}, seed=ag.env.eval_seeds(0))
    st = np.asarray(obs["observation"])[0, -1]
    ri = st.shape[0] - 1
    xy = [st[ri, :2].copy()]
    for _ in range(steps):
        a = np.atleast_2d(np.asarray(ag(obs, info)))
        obs, _, _, _, info = ag.env.step(a)
        xy.append(np.asarray(obs["observation"])[0, -1][ri, :2].copy())
    ag.env.close(); wandb.finish()
    return np.asarray(xy)


def real_trials(root, task, algo, stage, n, seed):
    """Only the trials of the SAME seed as the simulated rollout. Overlaying one
    seed's simulated policy on another seed's physical trials compares different
    policies and reads as a fidelity failure that is not one."""
    out = []
    for f in sorted(glob.glob(f"{root}/{task}/*/{algo}/*/eval_{stage}/{seed}.trajectories/*/trial_*.states.npz")):
        d = np.load(f)
        out.append(d["states"][:n, int(d["robot_entity_index"]), :2])
    return out


def draw_panel(ax, plt, root, task, algo, stage, seed, paper):
    n = STEPS[task] + 1
    ck = REPO / f"checkpoints/handoff/{task}_{algo}_{stage}_seed{seed}.best.pt"
    reals = real_trials(root, task, algo, stage, n, seed)
    # simulated first as a wide light band, physical dashed on top: where the two
    # agree the red sits inside the blue, which is the point of the figure.
    gap = spread = None
    if ck.is_file():
        sm = sim_rollout(task, algo, str(ck), seed, STEPS[task])
        ax.plot(sm[:, 0], sm[:, 1], color="#1f77b4", lw=3.2 if paper else 5.0, alpha=.45,
                label="simulated", zorder=2, solid_capstyle="round")
        if reals:
            m = min(len(sm), min(len(r) for r in reals))
            gap = float(np.mean([np.linalg.norm(sm[:m] - r[:m], axis=1).mean() * HALF_MM
                                 for r in reals]))
            if len(reals) > 1:
                spread = float(np.mean([np.linalg.norm(p[:m] - q[:m], axis=1).mean()
                                        for p, q in itertools.combinations(reals, 2)]) * HALF_MM)
        ax.scatter(*sm[0], c="k", s=14 if paper else 45, zorder=6)
    for i, r in enumerate(reals):
        ax.plot(r[:, 0], r[:, 1], color="#d62728", lw=.7 if paper else 1.1, alpha=.85,
                ls="--", zorder=4, label=f"physical ({len(reals)} trials)" if i == 0 else None)
    ax.add_patch(plt.Rectangle((-.9, -.9), 1.8, 1.8, fill=False, ls=":", ec="0.45",
                               lw=.8 if paper else 1.2))
    ax.set(xlim=(-1.02, 1.02), ylim=(-1.02, 1.02))
    ax.set_aspect("equal"); ax.grid(alpha=.25)
    name = algo + ("$^*$" if paper and algo in REWARD_AVAILABLE else "")
    if paper:
        if gap is not None and spread is not None:
            stats = f"\ngap {gap:.0f}, spread {spread:.0f} mm"
        else:
            stats = "" if gap is None else f"\ngap {gap:.0f} mm"
        ax.set_title(name + stats, fontsize=6.8, pad=3)
    else:
        ax.set_title(name + (f"\nmean gap {gap:.0f} mm" if gap is not None else ""),
                     fontsize=11, fontweight="bold")
    print(f"{task:13s} {algo:8s} gap={gap if gap is None else round(gap)} mm  "
          f"spread={spread if spread is None else round(spread)} mm  trials={len(reals)}")
    return len(reals)


def main():
    a = parse_args()
    import matplotlib; matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    if a.paper:
        plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                             "ytick.labelsize": 6, "legend.fontsize": 6})
        fig, axes = plt.subplots(len(a.task), len(ALGOS), sharex=True, sharey=True,
                                 figsize=(7.16, 1.62 * len(a.task) + 0.1),
                                 constrained_layout=True, squeeze=False)
    else:
        if len(a.task) != 1:
            sys.exit("without --paper, render one task per figure")
        fig, axes = plt.subplots(1, len(ALGOS), figsize=(3.5 * len(ALGOS), 3.9),
                                 constrained_layout=True, squeeze=False)
    for row, task in enumerate(a.task):
        for col, algo in enumerate(ALGOS):
            ax = axes[row, col]
            draw_panel(ax, plt, a.real, task, algo, a.stage, a.seed, a.paper)
            if not a.paper:
                ax.set_xlabel("normalised $x$")
                if col == 0:
                    ax.set_ylabel("normalised $y$")
                continue
            ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
            if row == len(a.task) - 1:
                ax.set_xlabel("normalised $x$", labelpad=1)
            if col == 0:
                label = re.sub(r"(?<=[a-z])(?=[A-Z])", "", task)
                ax.set_ylabel(f"{label}\nnormalised $y$", labelpad=1)
    # One legend for the figure, below the panels, so it covers no trajectory.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False,
               fontsize=7 if a.paper else 10, handlelength=2.4)
    tag = "_".join(a.task)
    out = a.out or f"artifacts/results/miracle_paper/figures/sim_real_trajectories_{tag}.pdf"
    Path(REPO / out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPO / out, bbox_inches="tight"); print("wrote", out)


if __name__ == "__main__":
    main()
