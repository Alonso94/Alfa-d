#!/usr/bin/env python
"""Quantify what factoring the evaluation buys, as numbers rather than examples.

The per-cell table shows that method behaviour depends on the task--embodiment
combination. That is an observation about examples. This script turns it into three
measured quantities a reviewer can check:

1. **Variance decomposition** of per-seed Demo AUC over method x task x embodiment.
   If interactions involving method account for as much variance as the method main
   effect, then "which method" explains no more than "which method, where".

2. **Cell-to-cell rank agreement.** For every pair of the nine cells, the Spearman
   correlation of the method score vector. This asks directly: if a benchmark
   evaluated on one task--embodiment pair, how well would it predict the ordering on
   another? Split by whether the two cells share a task, share an embodiment, or
   share neither, it also measures how much of a benchmark's predictive power comes
   from matching the factor. A label-shuffled null is reported alongside.

3. **Cell-count reliability.** How often a k-cell subset recovers the full-grid
   winner. Note this compares subsets against the mean of all nine cells, so it
   measures how strongly a conclusion depends on which cells were chosen -- internal
   heterogeneity -- not predictive validity against an external criterion. Quantity 2
   is the non-circular one and should carry the claim.

    uv run python scripts/make_paper_factorisation_analysis.py
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "artifacts/results/miracle_paper/runs.csv"
OUT = REPO / "artifacts/results/miracle_paper/paper_tables/factorisation_table.tex"

TASKS = ["MoveToRegion", "FixColour", "MoveToCorner"]
ROBOTS = ["discrete", "continuous", "panda"]
ALGOS = ["GAIFO", "SMODICE", "LABCO", "PPO", "LAPO"]
REWARD_FREE = ["GAIFO", "SMODICE", "LABCO"]


def load(variant, metric, runs=RUNS):
    r = pd.read_csv(runs)
    m = r[(r.suite == "miracle") & r.task.isin(TASKS) & r.robot.isin(ROBOTS)
          & r.completed & (r.variant == variant) & r.algorithm.isin(ALGOS)]
    if m.empty:
        sys.exit(f"no runs for variant {variant!r}")
    return m.groupby(["algorithm", "task", "robot", "seed"], as_index=False)[metric].mean()


def variance_decomposition(d, metric):
    """Share of total variance from each main effect and interaction."""
    y = d[metric].values
    gm = y.mean()
    tot = ((y - gm) ** 2).sum()

    def ss(keys):
        g = d.groupby(keys)[metric].mean()
        return ((g - gm) ** 2 * d.groupby(keys).size()).sum()

    ssA, ssT, ssR = ss(["algorithm"]), ss(["task"]), ss(["robot"])
    iAT = ss(["algorithm", "task"]) - ssA - ssT
    iAR = ss(["algorithm", "robot"]) - ssA - ssR
    iTR = ss(["task", "robot"]) - ssT - ssR
    ss3 = ss(["algorithm", "task", "robot"])
    i3 = ss3 - ssA - ssT - ssR - iAT - iAR - iTR
    return {
        "method": ssA / tot, "task": ssT / tot, "embodiment": ssR / tot,
        "method x task": iAT / tot, "method x embodiment": iAR / tot,
        "task x embodiment": iTR / tot, "three-way": i3 / tot,
        "residual (seed)": (tot - ss3) / tot,
    }


def cell_vectors(d, metric, seeds=None):
    out = {}
    for t in TASKS:
        for rb in ROBOTS:
            v = []
            for a in ALGOS:
                s = d[(d.algorithm == a) & (d.task == t) & (d.robot == rb)].set_index("seed")[metric]
                v.append(s.reindex(seeds).mean() if seeds is not None else s.mean())
            out[(t, rb)] = np.array(v)
    return out


def rank_agreement(d, metric, n_boot, rng):
    cells = [(t, rb) for t in TASKS for rb in ROBOTS]
    cv = cell_vectors(d, metric)
    groups = {"share task": [], "share embodiment": [], "share neither": []}
    allr = []
    for c1, c2 in itertools.combinations(cells, 2):
        rho = spearmanr(cv[c1], cv[c2]).statistic
        key = ("share task" if c1[0] == c2[0]
               else "share embodiment" if c1[1] == c2[1] else "share neither")
        groups[key].append(rho)
        allr.append(rho)

    seeds = sorted(d.seed.unique())

    def bar(sd):
        c = cell_vectors(d, metric, seeds=sd)
        # nanmean: a resample can leave a cell with all methods tied (e.g. all at the
        # floor), where Spearman is undefined; identical to mean when none is.
        return np.nanmean([spearmanr(c[a], c[b]).statistic
                        for a, b in itertools.combinations(cells, 2)])

    boot = [bar(list(rng.choice(seeds, len(seeds), replace=True))) for _ in range(n_boot)]
    null = []
    for _ in range(n_boot):
        c = {k: rng.permutation(v) for k, v in cv.items()}
        null.append(np.nanmean([spearmanr(c[a], c[b]).statistic
                             for a, b in itertools.combinations(cells, 2)]))
    return groups, np.mean(allr), np.percentile(boot, [2.5, 97.5]), \
        np.mean(null), np.percentile(null, [2.5, 97.5])


def reliability(d, metric, rng, n_sample=400):
    cells = [(t, rb) for t in TASKS for rb in ROBOTS]
    cv = cell_vectors(d, metric)
    full = np.mean([cv[c] for c in cells], axis=0)
    top = ALGOS[int(np.argmax(full))]
    rf_i = [ALGOS.index(a) for a in REWARD_FREE]
    rf_top = REWARD_FREE[int(np.argmax(full[rf_i]))]
    rows = []
    for k in range(1, len(cells) + 1):
        subs = list(itertools.combinations(range(len(cells)), k))
        if len(subs) > n_sample:
            subs = [tuple(rng.choice(len(cells), k, replace=False)) for _ in range(n_sample)]
        t1 = [ALGOS[int(np.argmax(np.mean([cv[cells[i]] for i in s], axis=0)))] == top for s in subs]
        rf1 = [REWARD_FREE[int(np.argmax(np.mean([cv[cells[i]] for i in s], axis=0)[rf_i]))] == rf_top
               for s in subs]
        rows.append((k, np.mean(t1), np.mean(rf1)))
    return top, rf_top, rows


def main():
    global ALGOS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="Demo")
    ap.add_argument("--metric", default="auc", choices=["auc", "final_success", "max_success"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--algos", nargs="+", default=ALGOS, choices=ALGOS,
                    help="methods ranked within each cell (default: all five); pass the "
                         "reward-free methods to check that the references do not drive the agreement")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--runs", default=str(RUNS),
                    help="runs.csv to read, e.g. one regime's collect_paper_results output")
    args = ap.parse_args()
    ALGOS = list(args.algos)
    rng = np.random.default_rng(args.seed)

    d = load(args.variant, args.metric, args.runs)
    n = len(d)
    var = variance_decomposition(d, args.metric)
    groups, rho_all, rho_ci, null_mean, null_ci = rank_agreement(d, args.metric, args.n_boot, rng)
    top, rf_top, rel = reliability(d, args.metric, rng)

    inter = var["method x task"] + var["method x embodiment"] + var["three-way"]
    print(f"design: {n} per-seed observations ({args.variant}, {args.metric})\n")
    print("1. variance decomposition")
    for k, v in var.items():
        print(f"     {k:22s} {100 * v:5.1f}%")
    print(f"     -> interactions involving method {100 * inter:.1f}% vs "
          f"method main effect {100 * var['method']:.1f}%\n")
    print(f"2. cell-to-cell rank agreement (Spearman over the {len(ALGOS)} methods)")
    for k, v in groups.items():
        print(f"     {k:18s} n={len(v):2d}  mean rho={np.mean(v):+.2f}")
    print(f"     all 36 pairs      mean rho={rho_all:+.2f}  "
          f"95% CI over seeds [{rho_ci[0]:+.2f}, {rho_ci[1]:+.2f}]")
    print(f"     shuffled null     mean rho={null_mean:+.2f}  "
          f"[{null_ci[0]:+.2f}, {null_ci[1]:+.2f}]\n")
    print(f"3. k-cell reliability (full-grid winner: {top}; reward-free: {rf_top})")
    for k, t1, rf1 in rel:
        print(f"     k={k}  top-1 {100 * t1:3.0f}%   reward-free top-1 {100 * rf1:3.0f}%")

    lines = [
        "% Auto-generated by scripts/make_paper_factorisation_analysis.py -- paste inline.",
        f"% variant={args.variant} metric={args.metric} n={n} bootstrap={args.n_boot}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Source of variance in per-seed \textsc{Demo} AUC & Share \\",
        r"\midrule",
        rf"Method & ${100 * var['method']:.1f}\%$ \\",
        rf"Task & ${100 * var['task']:.1f}\%$ \\",
        rf"Embodiment & ${100 * var['embodiment']:.1f}\%$ \\",
        rf"Method $\times$ task & ${100 * var['method x task']:.1f}\%$ \\",
        rf"Method $\times$ embodiment & ${100 * var['method x embodiment']:.1f}\%$ \\",
        rf"Task $\times$ embodiment & ${100 * var['task x embodiment']:.1f}\%$ \\",
        rf"Three-way & ${100 * var['three-way']:.1f}\%$ \\",
        rf"Residual (seed) & ${100 * var['residual (seed)']:.1f}\%$ \\",
        r"\midrule",
        rf"\emph{{All interactions involving method}} & $\mathbf{{{100 * inter:.1f}\%}}$ \\",
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
