#!/usr/bin/env python
"""Render the Figure-1 benchmark-space grid (MIRACLE_grid.pdf).

Restricted to what the paper reports: the three evaluated embodiments (discrete, continuous, Panda arm) on
the y-axis and the four reported tasks (three core + the MakeLine stress rung)
on the x-axis, with a difficulty dot per (embodiment, task) cell rising along
both axes.  Difficulty is a magnitude, so the dots use a single perceptually
ordered ramp (light amber -> dark red) rather than the old green->red
traffic-light gradient, which is ambiguous under red-green colour-vision
deficiency; the icons reuse scripts/icons/ so the teaser and the results grids
share one visual language.
"""
import argparse
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap

REPO = Path(__file__).resolve().parents[1]
ICON_DIR = REPO / "scripts/icons"
OUT_DIR = REPO / "artifacts/results/miracle_paper"

# Bottom-to-top: difficulty rises with embodiment mismatch.
ROBOTS = ["discrete", "continuous", "panda"]
ROBOT_LABEL = {"discrete": "Discrete", "continuous": "Continuous", "panda": "Robot arm"}
# Left-to-right: difficulty rises with relational task complexity.
TASKS = ["MoveToRegion", "MoveToCorner", "FixColour", "MakeLine"]
TASK_LABEL = {
    "MoveToRegion": "MoveToRegion",
    "MoveToCorner": "MoveToCorner",
    "FixColour": "FixColour",
    "MakeLine": "MakeLine",
}

# Single-hue-family sequential ramp (amber -> dark red): monotone in lightness,
# keeps the conventional "red = hard" endpoint, CVD-safe by lightness ordering.
DIFFICULTY_CMAP = LinearSegmentedColormap.from_list(
    "difficulty", ["#FFDF9E", "#F5A54A", "#E05C36", "#A31D1D"])

SUMMARY_CSV = REPO / "artifacts/results/miracle_paper/cell_summary.csv"
# Reference (reward-using) algorithms: their best AUC is what the cell is known
# to afford, so 1 - that is the measured difficulty of the cell.
REFERENCE_ALGORITHMS = ["PPO", "LAPO"]


def measured_difficulty(summary_csv=SUMMARY_CSV):
    """{(task, robot): 1 - best reference AUC} over the Demo variant.

    The dense-reward references bound what is achievable on a cell at the
    protocol budget, so the headroom they leave is the cell's difficulty as
    *measured* rather than as assumed from its position in the grid.
    """
    import csv as _csv
    summary_csv = Path(summary_csv)
    if not summary_csv.exists():
        return {}
    best = {}
    with summary_csv.open() as file:
        for row in _csv.DictReader(file):
            if (row.get("suite") != "miracle" or row.get("variant") != "Demo"
                    or row.get("algorithm") not in REFERENCE_ALGORITHMS):
                continue
            try:
                auc = float(row["auc_mean"])
            except (TypeError, ValueError, KeyError):
                continue
            key = (row["task"], row["robot"])
            best[key] = max(best.get(key, 0.0), auc)
    return {key: min(1.0, max(0.0, 1.0 - auc)) for key, auc in best.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="MIRACLE_grid", help="output stem under artifacts/results/miracle_paper")
    parser.add_argument("--difficulty", choices=["measured", "positional", "none"],
                        default="positional",
                        help="positional (default, and what the paper ships): the "
                             "designed rises-along-both-axes gradient; "
                             "measured: 1 - best dense-reference AUC per cell, which is "
                             "monotone in embodiment but NOT in task (MoveToCorner/panda "
                             "is the hardest cell, FixColour among the easiest); "
                             "none: neutral dots, design axes only.")
    parser.add_argument("--summary", default=str(SUMMARY_CSV))
    args = parser.parse_args()

    levels = measured_difficulty(args.summary) if args.difficulty == "measured" else {}
    if args.difficulty == "measured" and not levels:
        raise SystemExit(f"No measured difficulty available from {args.summary}; "
                         "run collect_paper_results.py first or pass --difficulty positional.")

    n_rows, n_cols = len(ROBOTS), len(TASKS)
    fig = plt.figure(figsize=(6.4, 6.2))
    gs = fig.add_gridspec(
        n_rows + 1, n_cols + 1,
        width_ratios=[1.35] + [1.0] * n_cols,
        height_ratios=[1.0] * n_rows + [1.35],
        wspace=0.08, hspace=0.10,
        left=0.02, right=0.98, top=0.86, bottom=0.12,
    )

    # Difficulty dots: one panel spanning the grid body keeps the arrows easy.
    ax = fig.add_subplot(gs[:n_rows, 1:])
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(-0.5, n_rows - 0.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])

    for ri in range(n_rows):        # ri = 0 bottom row (discrete)
        for ci in range(n_cols):
            if args.difficulty == "none":
                face = "0.88"
            elif args.difficulty == "measured":
                level = levels.get((TASKS[ci], ROBOTS[ri]))
                # A cell with no reference run stays neutral rather than
                # silently reading as "easy".
                face = "0.88" if level is None else DIFFICULTY_CMAP(level)
            else:
                # Assumed gradient: rises rightward (task) and upward
                # (embodiment), averaging the two normalized axis ranks.
                face = DIFFICULTY_CMAP(0.5 * (ci / (n_cols - 1) + ri / (n_rows - 1)))
            ax.scatter(ci, ri, s=1350, color=face,
                       edgecolors="0.7", linewidths=1.2, zorder=3)

    # Axis arrows along the icon edges.
    arrow_kw = dict(color="black", lw=2.2, length_includes_head=True,
                    head_width=0.10, head_length=0.14, clip_on=False, zorder=2)
    ax.arrow(-0.62, -0.5, 0.0, n_rows - 0.25, **arrow_kw)      # embodiment axis
    ax.arrow(-0.5, -0.62, n_cols - 0.25, 0.0, **arrow_kw)      # task axis

    # Robot-icon column (bottom-to-top order matches ri).
    for ri, robot in enumerate(ROBOTS):
        ax_i = fig.add_subplot(gs[n_rows - 1 - ri, 0])
        icon = ICON_DIR / f"robot_{robot}.png"
        if icon.exists():
            ax_i.imshow(mpimg.imread(icon))
        ax_i.set_xticks([]); ax_i.set_yticks([])
        for s in ax_i.spines.values():
            s.set_visible(False)
        ax_i.set_xlabel(ROBOT_LABEL[robot], fontsize=11, fontweight="bold", labelpad=2)

    # Task-icon row.  Labels are anchored below the axes box (not xlabel) so
    # icons with different aspect ratios cannot overlap their own caption.
    for ci, task in enumerate(TASKS):
        ax_i = fig.add_subplot(gs[n_rows, ci + 1])
        icon = ICON_DIR / f"task_{task}.png"
        if icon.exists():
            ax_i.imshow(mpimg.imread(icon))
        ax_i.set_xticks([]); ax_i.set_yticks([])
        for s in ax_i.spines.values():
            s.set_visible(False)
        ax_i.text(0.5, -0.10, TASK_LABEL[task], transform=ax_i.transAxes,
                  ha="center", va="top", fontsize=10, clip_on=False)

    ax_corner = fig.add_subplot(gs[n_rows, 0])
    ax_corner.axis("off")

    # Axis titles.
    fig.text(0.015, 0.55, "Embodiment mismatch", rotation=90,
             ha="left", va="center", fontsize=15, fontweight="bold")
    fig.text(0.56, 0.01, "Task complexity", ha="center", va="bottom",
             fontsize=15, fontweight="bold")

    # Difficulty colourbar header.
    cax = fig.add_axes([0.34, 0.905, 0.44, 0.028])
    fig.colorbar(ScalarMappable(cmap=DIFFICULTY_CMAP), cax=cax,
                 orientation="horizontal", ticks=[])
    cax.set_title("Difficulty", fontsize=15, fontweight="bold", pad=6)
    for s in cax.spines.values():
        s.set_linewidth(0.8)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = OUT_DIR / f"{args.out}.{ext}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"wrote {path}  ({path.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
