#!/usr/bin/env python
"""Regime comparison figure for MIRACLE: Demo learning AUC (left) and AUC_lambda
(right) on the nine core cells, per method, across the single regime and the
shared-policy regimes. Same estimands and intervals as make_paper_regime_table.py.

Grouped bars: methods on the x-axis, one bar per regime. Regimes use a single-hue
ramp from light (single) to dark (joint) plus a distinct hatch each, so they remain
distinguishable in greyscale and under colour-vision deficiency.

    uv run python scripts/make_paper_regime_figure.py \
        --runs single=artifacts/results/miracle_paper/runs.csv \
        --runs multi_task=artifacts/results/miracle_paper/multi_task/runs.csv \
        --runs multi_embodiment=artifacts/results/miracle_paper/multi_embodiment/runs.csv \
        --runs full=artifacts/results/miracle_paper/full/runs.csv
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_paper_main_summary_table as summary
from make_paper_regime_table import REFERENCES, REGIME_NAMES

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "artifacts/results/miracle_paper/figures"
REGIME_STYLE = [("#c6dbef", ""), ("#6baed6", "////"), ("#2171b5", "\\\\\\\\"), ("#08306b", "xxxx")]
LEGEND_NAMES = dict(REGIME_NAMES, multi_embodiment="Multi-emb.")
PANELS = [("demo_auc", r"\textsc{Demo} learning AUC"), ("auc_lambda", r"$\mathrm{AUC}_{\lambda}$")]


def collect(single_csv, runs_items):
    """{metric: {algo: [(mean, ci) per regime]}} and the regime order."""
    regimes = []
    values = {m: {a: [] for a in summary.ALGOS} for m, _ in PANELS}
    if single_csv:
        single = pd.read_csv(single_csv, comment="#").set_index("algorithm")
        regimes.append("single")
        for m, _ in PANELS:
            for a in summary.ALGOS:
                values[m][a].append((single.loc[a, m], single.loc[a, m + "_ci"]))
    for item in runs_items:
        name, path = item.split("=", 1)
        regimes.append(name)
        runs = summary.load_core_runs(path)
        for algo in summary.ALGOS:
            seed_demo, robust = summary.seed_metrics(runs, algo, "Demo")
            values["demo_auc"][algo].append(summary.mean_ci(seed_demo["auc"]))
            values["auc_lambda"][algo].append(summary.mean_ci(robust))
    return regimes, values


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--single", default=None,
                        help="optional precomputed single-regime aggregates (CSV)")
    parser.add_argument("--runs", action="append", required=True,
                        help="<regime>=<runs.csv>; repeat once per regime, in axis order")
    parser.add_argument("--out", default="miracle_regime_comparison")
    args = parser.parse_args()
    regimes, values = collect(args.single, args.runs)

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "hatch.linewidth": 0.5})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25), sharey=True)
    x = np.arange(len(summary.ALGOS))
    width = 0.8 / len(regimes)
    for ax, (metric, label) in zip(axes, PANELS):
        for k, (regime, (colour, hatch)) in enumerate(zip(regimes, REGIME_STYLE)):
            mean, ci = np.array([values[metric][a][k] for a in summary.ALGOS], dtype=float).T
            # White edges leave a thin gap between adjacent bars; the hatch is drawn
            # in a contrasting grey so it reads on both light and dark fills.
            ax.bar(x + (k - (len(regimes) - 1) / 2) * width, mean, width, color=colour,
                   hatch=hatch, edgecolor="white", linewidth=0.6,
                   label=LEGEND_NAMES.get(regime, regime))
            ax.errorbar(x + (k - (len(regimes) - 1) / 2) * width, mean, yerr=ci, fmt="none",
                        ecolor="0.25", elinewidth=0.7, capsize=0)
        ax.set_xticks(x, [a + ("*" if a in REFERENCES else "") for a in summary.ALGOS])
        ax.set_title(label.replace(r"\textsc{Demo}", "Demo"), fontsize=9)
        ax.set_ylim(0, 0.8)
        ax.grid(axis="y", color="0.9", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Score (core-pair mean)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{args.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {OUT_DIR / args.out}.pdf/.png")


if __name__ == "__main__":
    main()
