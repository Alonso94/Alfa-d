#!/usr/bin/env python
"""Summarise the FixColour reset-replay runs into the numbers quoted in the paper.

Reads the per-method CSVs written by ``scripts/replay_physical_resets.py`` (one file per
mode and method) and prints, for the 30 deployed checkpoints:

  * replay: successes per method/stage and arm, checkpoint-level Spearman correlation
    with physical success, and trial-level agreement;
  * sampled: mean success under the fitted reset distribution;
  * actreplay: pusher tracking error, object divergence, and proxy success of the
    physically executed action sequences;
  * onestep: one-step object error on contact steps.

    uv run python scripts/summarise_reset_replay.py
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
ORDER = ["PPO", "LAPO", "LABCO", "GAIFO", "SMODICE"]
CKPT = ["algorithm", "stage", "seed"]
TRIAL = CKPT + ["trial_idx"]
OBJ = ["obj0_err_mm", "obj1_err_mm", "obj2_err_mm"]


def load(runs, mode):
    files = sorted(glob.glob(str(runs / f"{mode}_*.csv")))
    return pd.concat([pd.read_csv(f) for f in files]) if files else None


def first_step(group, column, threshold):
    steps = group.loc[group[column] > threshold, "t"]
    return steps.min() if len(steps) else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default=str(REPO / "artifacts/results/miracle_paper/reset_replay_runs"))
    runs = Path(parser.parse_args().runs)

    replay = load(runs, "replay")
    trials = replay.pivot_table(index=TRIAL, columns="arm", values="sim_score_ever")
    trials["physical"] = replay[replay.arm == "nominal"].set_index(TRIAL).physical_score_ever
    print("== replay: successes out of 30 per method and stage")
    for stage in ("Demo", "jitter"):
        table = trials.xs(stage, level="stage").groupby(level="algorithm").sum().loc[ORDER]
        print(stage, "totals:", table.sum().astype(int).to_dict())
        print(table[["nominal", "full", "position", "yaw", "physical"]].astype(int).to_string())
    ckpt = trials.groupby(level=CKPT).mean()
    for arm in ("nominal", "full", "position", "yaw"):
        print(f"checkpoint Spearman {arm} vs physical: {spearmanr(ckpt[arm], ckpt.physical)[0]:.2f}")
    print(f"trial agreement: nominal {(trials.nominal == trials.physical).mean():.2f}, "
          f"full {(trials.full == trials.physical).mean():.2f}")
    print("full vs physical:\n", pd.crosstab(trials.full, trials.physical))

    sampled = load(runs, "sampled")
    if sampled is not None:
        means = sampled.groupby(CKPT).sim_score_ever.mean()
        print(f"\n== sampled: mean success {means.mean():.2f} "
              f"(nominal {ckpt.nominal.mean():.2f}, full replay {ckpt.full.mean():.2f}, "
              f"physical {ckpt.physical.mean():.2f}); Spearman vs physical "
              f"{spearmanr(means.loc[ckpt.index], ckpt.physical)[0]:.2f}")

    act = load(runs, "actreplay")
    if act is not None:
        act["obj_err"] = act[OBJ].max(axis=1)
        per_trial = act.groupby(TRIAL)[["sim_score_ever", "physical_score_ever"]].first()
        robot = act.groupby(TRIAL).apply(lambda g: first_step(g, "robot_err_mm", 10.0), include_groups=False)
        obj = act.groupby(TRIAL).apply(lambda g: first_step(g, "obj_err", 10.0), include_groups=False)
        contact = act[act.physical_object_moved].groupby(TRIAL).t.min()
        diverged = pd.DataFrame({"robot": robot, "obj": obj, "contact": contact}).dropna(subset=["obj"])
        print(f"\n== actreplay: pusher error median {act.robot_err_mm.median():.1f} mm, "
              f"p90 {act.robot_err_mm.quantile(0.9):.1f} mm; trials with pusher always within 10 mm "
              f"{robot.isna().mean():.2f}; trials with object error > 10 mm {obj.notna().mean():.2f}; "
              f"object diverges first {((diverged.robot.isna()) | (diverged.obj < diverged.robot)).mean():.2f}; "
              f"median steps from first contact {(diverged.obj - diverged.contact).median():.0f}")
        print(per_trial.groupby(level="algorithm").sum().loc[ORDER].astype(int).to_string())
        print(pd.crosstab(per_trial.sim_score_ever, per_trial.physical_score_ever))

    onestep = load(runs, "onestep")
    if onestep is not None:
        moved = pd.concat([onestep.loc[onestep[f"obj{k}_moved"], f"obj{k}_err_mm"] for k in range(3)])
        still = onestep.loc[~onestep.physical_object_moved, OBJ].max(axis=1)
        print(f"\n== onestep: moved-object error median {moved.median():.1f} mm (p90 "
              f"{moved.quantile(0.9):.1f}, n={len(moved)}); no-contact steps {still.median():.1f} mm; "
              f"robot {onestep.robot_err_mm.median():.1f} mm (includes restart from rest)")


if __name__ == "__main__":
    main()
