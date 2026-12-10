#!/usr/bin/env python
"""Reset-state sensitivity of the deployed FixColour policies to the physical reset.

For each method's seed-0 Demo checkpoint (the policies deployed on the Franka arm), the
nominal simulated reset observation of the point-mass proxy is perturbed one field at a
time with the values measured at the physical resets of that checkpoint's ten trials:
object yaw (the quaternion columns) or object position (x, y). The change in the
deterministic first action is reported as the L2 norm on the two active action
dimensions, averaged over the ten trials, for

  * raw policy outputs (before any clipping; e.g. PPO's unbounded Gaussian mean), and
  * executed actions, clipped to [-1, 1] as the attractor controller does.

The same resets give the reset offsets the probe substitutes: per object, the position
error (mm) and the absolute yaw difference (degrees, raw quaternion yaw, no shape
symmetry removed) between the physical and the nominal simulated reset. They are written
per method (its ten seed-0 resets) and over every FixColour trial of both checkpoints
(--offsets_out).

Forward passes only; no training and no hardware. Entity rows are matched by index:
the physical records and the simulator list FixColour entities in the same order
(3 goal regions, 3 shapes, robot).

    uv run python scripts/probe_reset_sensitivity.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

ALGOS = ["PPO", "LAPO", "LABCO", "GAIFO", "SMODICE"]
ENCODER = {"LABCO": "attention_sum", "LAPO": "attention_sum"}
DATA = REPO / "benchmark_results/real_world/single/realrobot/FixColour/Demo"
OBJECTS = [3, 4, 5]                 # Shape rows in FixColour
POSITION, YAW = slice(0, 2), slice(3, 7)
ACTIVE_DIMS = 2                     # point-mass / attractor action
HALF_WIDTH_MM = 275.0               # normalised arena coordinate -> mm


def yaw_deg(state):
    """Planar yaw of quaternion columns 3:7 (w, x, y, z) of entity rows."""
    return np.degrees(2 * np.arctan2(state[..., 6], state[..., 3]))


def reset_offsets(states, nominal):
    """states: [N, E, D] physical resets -> per-object (position mm, |yaw| deg), each [N, 3]."""
    position = np.linalg.norm(states[:, OBJECTS, :2] - nominal[OBJECTS, :2], axis=-1) * HALF_WIDTH_MM
    yaw = (yaw_deg(states[:, OBJECTS]) - yaw_deg(nominal[OBJECTS]) + 180) % 360 - 180
    return position, np.abs(yaw)


def first_action(agent, obs, info):
    agent._eval_deterministic = True
    try:
        action = agent.predict_action(obs, info)
    finally:
        agent._eval_deterministic = False
    return np.asarray(action)[0, :ACTIVE_DIMS]


def substituted(obs, physical, fields):
    out = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in obs.items()}
    for row in OBJECTS:
        out["observation"][0, :, row, fields] = physical[row, fields]   # every stacked frame
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", default=str(REPO / "checkpoints/handoff"))
    parser.add_argument("--out", default=str(REPO / "artifacts/results/miracle_paper/reset_sensitivity.csv"))
    parser.add_argument("--offsets_out", default=str(REPO / "artifacts/results/miracle_paper/reset_offsets.csv"))
    args = parser.parse_args()

    import alfa_d
    from miracle import ENV_CONFIGS
    options = {"task_name": "FixColour", "robot_type": "pointmass",
               "variant_config": ENV_CONFIGS["FixColour"]["variants"]["Demo"]}
    rows, offsets = [], []
    for algo in ALGOS:
        encoder = ENCODER.get(algo, "attention_conditioning")
        agent = alfa_d.MiracleAgent(
            tasks=["FixColour"], robot_types=["pointmass"], seed=0, encoder=encoder,
            mode="single", use_wandb=False, reward_mode="none", dense_reward=False,
            canonicalize_robot=True,
            benchmark_protocol_override={"interaction_budget": 1, "eval_interval": 1,
                                         "num_evaluations": 1, "eval_variant": ["Demo"]})
        alfa_d.ALGORITHMS[algo](agent)
        agent.load_policy(Path(args.checkpoints) / f"FixColour_{algo}_Demo_seed0.best.pt")
        obs, info = agent.env.reset(options=options, seed=agent.env.eval_seeds(0))
        nominal = first_action(agent, obs, info)

        trials = [json.loads(line) for line in
                  (DATA / algo / encoder / "eval_Demo" / "0.trials.jsonl").read_text().splitlines()]
        deltas = {k: [] for k in ("yaw_raw", "yaw_clip", "pos_raw", "pos_clip")}
        for trial in trials:
            physical = np.asarray(trial["achieved_reset_state"], dtype=np.float32)
            for name, fields in (("yaw", YAW), ("pos", POSITION)):
                action = first_action(agent, substituted(obs, physical, fields), info)
                deltas[name + "_raw"].append(np.linalg.norm(action - nominal))
                deltas[name + "_clip"].append(np.linalg.norm(np.clip(action, -1, 1) - np.clip(nominal, -1, 1)))
        row = {"algorithm": algo, "trials": len(trials),
               "norm_raw": float(np.linalg.norm(nominal)),
               "norm_clip": float(np.linalg.norm(np.clip(nominal, -1, 1)))}
        row.update({k: float(np.mean(v)) for k, v in deltas.items()})
        row.update({k + "_min": float(np.min(v)) for k, v in deltas.items()})
        row.update({k + "_max": float(np.max(v)) for k, v in deltas.items()})
        sim = np.asarray(obs["observation"])[0, -1]
        position, yaw = reset_offsets(np.asarray([t["achieved_reset_state"] for t in trials], np.float32), sim)
        offsets.append({"scope": f"{algo} seed0 Demo", "trials": len(trials),
                        **{f"pos_mm_{i}": float(position[:, i].mean()) for i in range(len(OBJECTS))},
                        **{f"yaw_deg_{i}": float(yaw[:, i].mean()) for i in range(len(OBJECTS))},
                        **{f"yaw_deg_min_{i}": float(yaw[:, i].min()) for i in range(len(OBJECTS))},
                        **{f"yaw_deg_max_{i}": float(yaw[:, i].max()) for i in range(len(OBJECTS))}})
        row["yaw_pct_raw"] = 100 * row["yaw_raw"] / row["norm_raw"]
        row["yaw_pct_clip"] = 100 * row["yaw_clip"] / row["norm_clip"] if row["norm_clip"] else float("nan")
        row["yaw_pct_raw_min"] = 100 * row["yaw_raw_min"] / row["norm_raw"]
        row["yaw_pct_raw_max"] = 100 * row["yaw_raw_max"] / row["norm_raw"]
        rows.append(row)
        agent.results = {}
        agent.close()
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    all_states = np.asarray([json.loads(line)["achieved_reset_state"]
                             for path in sorted(DATA.glob("*/*/eval_*/*.trials.jsonl"))
                             if path.parent.name in ("eval_Demo", "eval_jitter")
                             for line in path.read_text().splitlines()], np.float32)
    position, yaw = reset_offsets(all_states, sim)
    offsets.append({"scope": "all FixColour Demo+jitter trials", "trials": len(all_states),
                    **{f"pos_mm_{i}": float(position[:, i].mean()) for i in range(len(OBJECTS))},
                    **{f"yaw_deg_{i}": float(yaw[:, i].mean()) for i in range(len(OBJECTS))},
                    **{f"yaw_deg_min_{i}": float(yaw[:, i].min()) for i in range(len(OBJECTS))},
                    **{f"yaw_deg_max_{i}": float(yaw[:, i].max()) for i in range(len(OBJECTS))}})

    for path, table in ((Path(args.out), rows), (Path(args.offsets_out), offsets)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
        print(f"wrote {path}")
    for o in offsets:
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in o.items()})


if __name__ == "__main__":
    main()
