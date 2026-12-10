#!/usr/bin/env python
"""Supporting statistics for the shared-policy regime results, beyond the tables:

* per-cell interaction budget: each collection round trains one (task, robot) cell
  in a shuffled cycle, so a cell receives ~ budget / n_cells steps (single regime:
  the cell's own budget);
* floor cells: core cells where every method's mean Demo AUC is < --floor, where the
  Spearman rank agreement is undefined or ties; and the rank agreement over the
  remaining cells (same estimator as make_paper_factorisation_analysis.py);
* outcome bimodality: fraction of (cell, seed) runs whose final Demo score is 0,
  strictly between 0 and 0.6, or >= 0.6;
* mean Demo learning curve over core cells and seeds at 10%,...,100% of training,
  to separate run-to-run volatility from a systematic late decline in the
  peak-final loss;
* Spearman association between Demo and TestJitter final scores at each lambda over
  seed-level core cells -- make_teaser_panels.shift_association, the estimator of
  the single-regime values reported in the robustness section.

Writes one JSON per regime next to its runs.csv.

    uv run python scripts/make_paper_regime_stats.py --regime multi_task --regime full
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from make_teaser_panels import LADDER, shift_association

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "artifacts/results/miracle_paper"
TASKS = ["MoveToRegion", "FixColour", "MoveToCorner"]
ROBOTS = ["discrete", "continuous", "panda"]
DECILES = np.linspace(0.1, 1.0, 10)


def per_cell_budget(jobs_file):
    """Steps one (task, robot) cell receives, per stage job (cells share the budget)."""
    out = {}
    for line in Path(jobs_file).read_text().splitlines():
        job = json.loads(line)
        cells = [(t, r) for t in (job.get("tasks") or [job["task"]])
                 for r in (job.get("robots") or [job["robot"]])]
        for cell in cells:
            out["/".join(cell)] = job["interaction_budget"] / len(cells)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--regime", action="append", required=True)
    parser.add_argument("--floor", type=float, default=0.05)
    args = parser.parse_args()

    for regime in args.regime:
        all_runs = pd.read_csv(RESULTS / regime / "runs.csv")
        all_runs = all_runs[all_runs.task.isin(TASKS) & all_runs.robot.isin(ROBOTS)
                            & all_runs.completed]
        runs = all_runs[all_runs.variant == "Demo"]
        cell_auc = runs.groupby(["task", "robot", "algorithm"]).auc.mean().unstack()
        informative = cell_auc[cell_auc.max(axis=1) >= args.floor]
        rhos = [spearmanr(informative.loc[a], informative.loc[b]).statistic
                for a, b in itertools.combinations(informative.index, 2)]

        final = runs.final_success
        bimodal = runs.assign(bin=np.select([final == 0, final < 0.6], ["zero", "partial"], "high"))
        fractions = (bimodal.groupby("algorithm").bin.value_counts(normalize=True)
                     .unstack(fill_value=0.0).round(3).to_dict(orient="index"))

        curves = {}
        eval_points = pd.read_csv(RESULTS / regime / "eval_points.csv")
        eval_points = eval_points[eval_points.task.isin(TASKS) & eval_points.robot.isin(ROBOTS)
                                  & (eval_points.variant == "Demo")]
        for algo, group in eval_points.groupby("algorithm"):
            values = []
            for _, run in group.groupby(["task", "robot", "seed"]):
                run = run.sort_values("step")
                idx = np.clip(np.round(DECILES * len(run)).astype(int) - 1, 0, len(run) - 1)
                values.append(run.success.to_numpy()[idx])
            curves[algo] = np.round(np.mean(values, axis=0), 3).tolist()

        stats = {
            "regime": regime,
            "per_cell_budget": per_cell_budget(
                REPO / f"artifacts/jobs/miracle_paper/stages/miracle_{regime}/jobs.jsonl"),
            "floor": args.floor,
            "floor_cells": ["/".join(c) for c in cell_auc.index.difference(informative.index)],
            "rank_agreement_informative_cells": {
                "n_cells": len(informative), "n_pairs": len(rhos),
                "mean_rho": round(float(np.nanmean(rhos)), 3) if rhos else None},
            "final_demo_outcome_fractions": fractions,
            "mean_demo_curve_deciles": curves,
            "zero_across_ladder_fraction": round(float(
                (all_runs[all_runs.variant.str.match("Demo|TestJitter_s")]
                 .pivot_table(index=["algorithm", "task", "robot", "seed"], columns="variant",
                              values="final_success").max(axis=1) == 0).mean()), 3),
            "demo_vs_shift_spearman": {f"{lam:g}": {"rho": round(float(rho), 3), "n": int(n)}
                                       for lam, (rho, n) in zip(LADDER, shift_association(all_runs))},
        }
        out = RESULTS / regime / "regime_stats.json"
        out.write_text(json.dumps(stats, indent=2) + "\n")
        print(f"{regime}: floor cells {stats['floor_cells']}; "
              f"rho(informative)={stats['rank_agreement_informative_cells']}; wrote {out}")


if __name__ == "__main__":
    main()
