#!/usr/bin/env python
"""Demo learning-curve grids of the shared-policy regimes, with the panels that one
shared policy covers tinted (collect_paper_results.write_curve_grid, policy_groups):
multi-task -> one policy per robot (rows), multi-embodiment -> one per task (columns),
joint ("full") -> one policy over the grid. Reads the eval_points.csv written by
collect_paper_results.py for each regime, so nothing is re-collected.

    uv run python scripts/make_paper_regime_curve_grids.py
"""

import argparse
import csv
from pathlib import Path

import collect_paper_results as paper

RESULTS = Path("artifacts/results/miracle_paper")
REGIMES = [("multi_task", "row", "miracle_multi_task_curve_grid_Demo"),
           ("multi_embodiment", "col", "miracle_multi_embodiment_curve_grid_Demo"),
           ("full", "all", "miracle_joint_curve_grid_Demo")]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(RESULTS))
    parser.add_argument("--out_dir", default=str(RESULTS / "regime_grids"))
    parser.add_argument("--variant", default="Demo")
    args = parser.parse_args()
    paper.BAND_MODE = "se"     # the published regime grids use +-1 standard-error bands
    for regime, groups, name in REGIMES:
        with (Path(args.results) / regime / "eval_points.csv").open() as fh:
            rows = [r for r in csv.DictReader(fh) if r.get("stage") != "pointmass"]
        paper.write_curve_grid(Path(args.out_dir), rows, variants=[args.variant], name=name,
                               policy_groups=groups)
        print(f"{regime}: {Path(args.out_dir) / 'figures' / name}.pdf")


if __name__ == "__main__":
    main()
