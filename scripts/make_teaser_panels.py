#!/usr/bin/env python
"""Data panels for the MIRACLE teaser figure: three 2:1 panels, one per headline finding.

1. Best reward-free Demo AUC per task--embodiment cell (the values in Table II).
2. Spearman association between Demo and shifted final success over the seed-level
   cells, along the TestJitter ladder (the values quoted in the robustness section).
3. FixColour Demo checkpoints: proxy score (peak on the selection variant of the
   deployed .best.pt, mean over three seeds) against physical success over thirty
   zero-shot trials.

Every plotted value is computed from the result files and printed, never typed in.

    uv run python scripts/make_teaser_panels.py \
        --real benchmark_results/real_world/single/realrobot \
        --out-dir artifacts/results/miracle_paper/figures/teaser
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from collect_paper_results import ALGORITHM_COLORS  # noqa: E402
import make_real_seed_table as real  # noqa: E402

RUNS = REPO / "artifacts/results/miracle_paper/runs.csv"
PROXY = REPO / "benchmark_results/miracle/single/pointmass"
TASKS = ["MoveToRegion", "FixColour", "MoveToCorner"]
ROBOTS = ["discrete", "continuous", "panda"]
ROBOT_LABEL = {"discrete": "Discrete", "continuous": "Continuous", "panda": "Panda"}
ALGOS = ["PPO", "LAPO", "LABCO", "GAIFO", "SMODICE"]
REFERENCES = {"PPO", "LAPO"}
REWARD_FREE = ["LABCO", "GAIFO", "SMODICE"]
LADDER = [0.25, 0.5, 1, 1.5, 2]
SIZE = (3.2, 1.6)  # inches, 160:80
DPI = 600
LINE_BLUE = "#1f5fa8"


def display(algo):
    return algo + ("*" if algo in REFERENCES else "")


def encoder(algo):
    return "attention_sum" if algo in ("LABCO", "LAPO") else "attention_conditioning"


def miracle_runs():
    r = pd.read_csv(RUNS)
    return r[(r.suite == "miracle") & r.task.isin(TASKS) & r.robot.isin(ROBOTS)
             & r.completed & r.algorithm.isin(ALGOS)]


def best_reward_free_auc(r):
    """Same estimator as Table II: per-seed mean AUC, averaged over seeds, best reward-free method."""
    d = r[r.variant == "Demo"]
    out = np.full((len(TASKS), len(ROBOTS)), np.nan)
    for i, task in enumerate(TASKS):
        for j, robot in enumerate(ROBOTS):
            out[i, j] = max(
                d[(d.algorithm == a) & (d.task == task) & (d.robot == robot)]
                .groupby("seed")["auc"].mean().mean()
                for a in REWARD_FREE)
    return out


def shift_association(r):
    """Spearman(Demo, TestJitter at lambda) over (method, task, robot, seed) final success."""
    wide = r.pivot_table(index=["algorithm", "task", "robot", "seed"], columns="variant",
                         values="final_success", aggfunc="mean")
    out = []
    for lam in LADDER:
        pair = wide[["Demo", f"TestJitter_s{lam:g}"]].dropna()
        out.append((spearmanr(pair.iloc[:, 0], pair.iloc[:, 1]).statistic, len(pair)))
    return out


def fixcolour_proxy_and_physical(real_root):
    data = real.load(real_root)
    rows = []
    for algo in ALGOS:
        peaks = []
        for seed in real.SEEDS:
            f = PROXY / "FixColour" / "Demo" / algo / encoder(algo) / "final" / f"{seed}.npy"
            if not f.exists():
                sys.exit(f"missing proxy curve {f}")
            peaks.append(float(np.load(f, allow_pickle=True)[:, 1].max()))
        counts = real.counts_for(data, "FixColour", algo, "eval_Demo", "score_ever_max")
        rows.append((algo, peaks, counts))
    return rows


def save(fig, out_dir, stem):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=DPI)
    print(f"wrote {out_dir / stem}.{{pdf,png,svg}}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--real", default=str(real.REAL), help="root of the recorded real-robot result tree")
    ap.add_argument("--out-dir", default=str(REPO / "artifacts/results/miracle_paper/figures/teaser"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
                         "font.family": "DejaVu Sans", "svg.fonttype": "none"})
    r = miracle_runs()

    # 1. best reward-free Demo AUC
    grid = best_reward_free_auc(r)
    print("best reward-free Demo AUC (rows MoveToRegion, FixColour, MoveToCorner; cols discrete, continuous, panda):")
    print(np.round(grid, 2))
    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(TASKS)):
        for j in range(len(ROBOTS)):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if grid[i, j] > 0.55 else "black")
    ax.set_xticks(range(len(ROBOTS)), [ROBOT_LABEL[x] for x in ROBOTS])
    ax.set_yticks(range(len(TASKS)), TASKS)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # Inner separators only: an outer grid line is clipped at the axes edge and leaves a
    # coloured sliver beside the last column.
    for k in range(1, len(ROBOTS)):
        ax.axvline(k - 0.5, color="white", linewidth=1.5)
    for k in range(1, len(TASKS)):
        ax.axhline(k - 0.5, color="white", linewidth=1.5)
    cb = fig.colorbar(im, ax=ax, ticks=[0, 0.5, 1], fraction=0.05, pad=0.03)
    cb.set_label("Best reward-free\nDemo AUC", fontsize=7)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6.5, length=2)
    save(fig, out_dir, "teaser_best_auc")
    plt.close(fig)

    # 2. Spearman association along the ladder
    assoc = shift_association(r)
    print("Spearman(Demo, shifted final success):",
          ", ".join(f"lambda={l:g}: {rho:.3f} (n={n})" for l, (rho, n) in zip(LADDER, assoc)))
    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    rhos = [rho for rho, _ in assoc]
    ax.plot(LADDER, rhos, color=LINE_BLUE, linewidth=1.6, marker="o", markersize=4.5, zorder=3)
    for lam, rho in zip(LADDER, rhos):
        ax.annotate(f"{rho:.3f}", (lam, rho), textcoords="offset points", xytext=(0, 5),
                    ha="center", fontsize=7, color=LINE_BLUE)
    ax.set_xticks(LADDER, [f"{l:g}" for l in LADDER])
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlim(0.1, 2.15)
    ax.set_xlabel(r"Initial-state shift $\lambda$", labelpad=1)
    ax.set_ylabel("Spearman $\\rho$\n(Demo vs. shifted)", labelpad=2)
    ax.grid(axis="y", color="0.88", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, out_dir, "teaser_shift_spearman")
    plt.close(fig)

    # 3. FixColour proxy vs physical
    rows = fixcolour_proxy_and_physical(args.real)
    print("FixColour Demo checkpoints: method, proxy peak per seed, physical successes per seed (of 10)")
    for algo, peaks, counts in rows:
        print(f"  {algo:8s} proxy {peaks} -> {np.mean(peaks):.2f} | physical {counts} -> "
              f"{sum(counts)}/{10 * len(counts)} = {sum(counts) / (10 * len(counts)):.2f}")
    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    x = np.arange(len(ALGOS))
    width = 0.38
    for i, (algo, peaks, counts) in enumerate(rows):
        color = ALGORITHM_COLORS.get(algo, "0.5")
        proxy = float(np.mean(peaks))
        phys = sum(counts) / (10 * len(counts))
        ax.bar(x[i] - width / 2, proxy, width, color=color, alpha=0.3, edgecolor=color, linewidth=0.8)
        ax.bar(x[i] + width / 2, phys, width, color=color, edgecolor=color, linewidth=0.8)
        ax.text(x[i] - width / 2, proxy + 0.03, f"{proxy:.2f}", ha="center", va="bottom", fontsize=6)
        ax.text(x[i] + width / 2, phys + 0.03, f"{phys:.2f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x, [display(a) for a in ALGOS])
    ax.set_ylim(0, 1.22)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("FixColour score", labelpad=2)
    ax.grid(axis="y", color="0.88", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(handles=[Patch(facecolor="0.55", alpha=0.3, edgecolor="0.4", label="Proxy (sim)"),
                       Patch(facecolor="0.4", edgecolor="0.4", label="Physical")],
              loc="upper right", ncol=2, frameon=False, handlelength=1.2, columnspacing=0.8,
              bbox_to_anchor=(1.0, 1.04))
    save(fig, out_dir, "teaser_fixcolour_sim_real")
    plt.close(fig)


if __name__ == "__main__":
    main()
