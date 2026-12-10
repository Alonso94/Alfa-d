#!/usr/bin/env python
"""Open-loop check: does an identical FIXED action sequence produce the same
robot displacement in sim (pointmass) and on the real arm (attractor control)?

No policy and no task scoring involved -- this isolates actuator/controller
fidelity from checkpoint behaviour and from the real object-perception issue
(the pushed block, not the robot, is what perception sometimes loses; the
robot's own position comes from forward kinematics and is unaffected). Uses
FixColour only because its entity layout/robot index is already known-good
from tonight's trials; the movable blocks are irrelevant to this check and
get auto-reset by the next real trial regardless.

Run sim first, then real, then diff the two saved traces:
    uv run python scripts/check_sim_real_action_match.py --mode sim
    uv run python scripts/check_sim_real_action_match.py --mode real --arm franka --camera zed
    uv run python scripts/check_sim_real_action_match.py --mode diff
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

# Richer probe than v1: bang-bang direction reversals (the exact input shape a
# saturated policy produces) on x, then y, then diagonal -- each 4 +/- pairs,
# net target drift ~0 per segment (max excursion ~0.1 normalized units from
# wherever the segment starts, so it never approaches a workspace edge) -- then
# a short small-amplitude ramp to probe a modest net displacement. No policy,
# so this is exactly the same sequence for both modes.
FIXED_ACTIONS = (
    [[1.0, 0.0], [-1.0, 0.0]] * 4 +   # x bang-bang, net drift 0
    [[0.0, 1.0], [0.0, -1.0]] * 4 +   # y bang-bang, net drift 0
    [[1.0, 1.0], [-1.0, -1.0]] * 4 +  # diagonal bang-bang, net drift 0
    [[0.3, 0.3]] * 4                  # small net ramp (~0.12 normalized units/axis)
)

# `position` mode interprets an action as an ABSOLUTE arena target, not a
# direction/delta -- feeding it FIXED_ACTIONS (+-1) would command alternating
# opposite-corner jumps every step, a wildly different (and non-comparable)
# probe. This sequence instead nudges the ABSOLUTE target by small amounts
# around the known, repeatedly-confirmed nominal start pose (0.368, 0.586),
# mirroring the same x/y/diag/ramp structure at a scale (+-0.05, then a
# 0.03/step ramp) chosen to land well inside every workspace limit found
# tonight.
_START = (0.368, 0.586)
POSITION_ACTIONS = (
    [[_START[0] + 0.05, _START[1]], [_START[0] - 0.05, _START[1]]] * 4 +
    [[_START[0], _START[1] + 0.05], [_START[0], _START[1] - 0.05]] * 4 +
    [[_START[0] + 0.05, _START[1] + 0.05], [_START[0] - 0.05, _START[1] - 0.05]] * 4 +
    [[_START[0] + 0.03 * i, _START[1] + 0.03 * i] for i in range(1, 5)]
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["sim", "real", "diff"], required=True)
    p.add_argument("--regime", choices=["attractor", "position", "velocity"], default="attractor")
    p.add_argument("--probe", choices=["bangbang", "saturated"], default="bangbang",
                   help="bangbang: small reversing excursions (actuator fidelity at "
                        "short range). saturated: sustained one-sign diagonal (the "
                        "regime a saturated policy actually produces)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--step-scale", type=float, default=0.10)
    p.add_argument("--damping", type=float, default=None,
                    help="override PointMassRobot.DAMPING for this sim run only "
                         "(for offline sweeps against an already-collected real trace)")
    p.add_argument("--arm", default="franka")
    p.add_argument("--camera", default="zed")
    p.add_argument("--robot_config", default=str(Path.home() / "miracle_rig" / "robot.yaml"))
    p.add_argument(
        "--entity-record",
        default=("benchmark_results/real_world/single/realrobot/FixColour/Demo/"
                 "PPO/attention_conditioning/eval_Demo/0.trials.jsonl"),
    )
    p.add_argument("--output-dir", default="benchmark_results/trajectory_comparisons/action_match")
    return p.parse_args()


# Sustained saturated diagonal: the regime that actually decides transfer (a
# saturated policy commands one sign for many steps). Starts at the nominal pose
# (0.368, 0.586) and drives toward -x/-y, which has ~12 steps of clean travel
# before either axis reaches TGT_LIMIT, so every step here is executed at the
# controller's real ceiling. The bang-bang probe cannot measure this: it reverses
# every step, so it never lets the target run ahead of the arm.
SATURATED_ACTIONS = [[-1.0, -1.0]] * 12

def _actions_for(regime, probe="bangbang"):
    if probe == "saturated":
        return SATURATED_ACTIONS
    return POSITION_ACTIONS if regime == "position" else FIXED_ACTIONS


def run_sim(args):
    import wandb
    import alfa_d
    from miracle import ENV_CONFIGS
    from miracle.entities.robots.pointmass_robot import PointMassRobot
    import compare_fixcolour_trajectories as cft

    PointMassRobot.STEP_SCALE = float(args.step_scale)
    PointMassRobot.CONTROL_REGIME = args.regime
    if args.damping is not None:
        PointMassRobot.DAMPING = float(args.damping)
    protocol = {"eval_variant": ["Demo"], "interaction_budget": 1, "eval_interval": 1, "num_evaluations": 1}
    agent = alfa_d.MiracleAgent(
        tasks=["FixColour"], robot_types=["pointmass"], seed=args.seed,
        encoder="attention_conditioning", mode="single", num_envs=1,
        use_wandb=False, reward_mode="none", dense_reward=True,
        canonicalize_robot=True, benchmark_protocol_override=protocol,
    )
    options = {"task_name": "FixColour", "robot_type": "pointmass",
               "variant_config": ENV_CONFIGS["FixColour"]["variants"]["Demo"]}
    xy = []
    try:
        obs, infos = agent.env.reset(options=options, seed=agent.env.eval_seeds(0))
        state = np.asarray(obs["observation"])[0, -1]
        names, types, robot_index = cft._entity_metadata(args.entity_record, state.shape[0])
        xy.append(state[robot_index, :2].copy())
        for action in _actions_for(args.regime, args.probe):
            obs, _, _, _, infos = agent.env.step(np.asarray([action], dtype=np.float32))
            state = np.asarray(obs["observation"])[0, -1]
            xy.append(state[robot_index, :2].copy())
    finally:
        agent.env.close()
        wandb.finish()
    return np.asarray(xy)


def run_real(args):
    import alfa_d
    import compare_fixcolour_trajectories as cft

    robot_config = args.robot_config
    if args.regime != "attractor":
        # Never edit the live rig config: load it, override control_regime, and
        # write a scratch copy. Reverts automatically -- the original file is
        # never touched.
        import yaml
        import tempfile
        with open(args.robot_config) as f:
            cfg = yaml.safe_load(f)
        cfg["interface"]["control_regime"] = args.regime
        fd, robot_config = tempfile.mkstemp(suffix=f"_{args.regime}.yaml")
        with os.fdopen(fd, "w") as f:
            yaml.safe_dump(cfg, f)
        print(f"[regime={args.regime}] scratch robot_config: {robot_config}")

    agent = alfa_d.RealWorldAgent(
        task="FixColour", robot_type="realrobot", seed=args.seed,
        encoder="attention_conditioning", variant="Demo",
        use_wandb=False, show_progress=False, dense_reward=True,
        canonicalize_robot=True,
        benchmark_protocol_override={"eval_variant": ["Demo"], "interaction_budget": 1,
                                      "eval_interval": 1, "num_evaluations": 1},
        arm=args.arm, camera=args.camera, camera_serial=None, stereo=True, wrist=False,
        robot_config=robot_config, confirm_placement=False,
    )
    # agent construction already performed the initial reset (base.py __init__).
    state = np.asarray(agent.obs["observation"])[0, -1]
    names, types, robot_index = cft._entity_metadata(args.entity_record, state.shape[0])
    xy = [state[robot_index, :2].copy()]
    for action in _actions_for(args.regime, args.probe):
        obs, _, _, _, infos = agent.env.step(np.asarray([action], dtype=np.float32))
        state = np.asarray(obs["observation"])[0, -1]
        xy.append(state[robot_index, :2].copy())
    return np.asarray(xy)


def main():
    args = parse_args()
    import os
    os.chdir(ROOT)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "diff":
        sim_xy = np.load(output_dir / f"sim_xy_{args.regime}_{args.probe}.npy")
        real_xy = np.load(output_dir / f"real_xy_{args.regime}_{args.probe}.npy")
        n = min(len(sim_xy), len(real_xy))
        print(f"{'step':>4}  {'sim x':>8} {'sim y':>8}   {'real x':>8} {'real y':>8}   "
              f"{'d(sim)':>8} {'d(real)':>8}")
        sim_disp = sim_xy - sim_xy[0]
        real_disp = real_xy - real_xy[0]
        segment_bounds = [0, 8, 16, 24, 28]
        segment_names = ["x bang-bang", "y bang-bang", "diag bang-bang", "ramp"]
        seg_of = {}
        for name, (lo, hi) in zip(segment_names, zip(segment_bounds, segment_bounds[1:])):
            for i in range(lo, hi + 1):
                seg_of[i] = name
        for i in range(n):
            gap = np.linalg.norm(sim_xy[i] - real_xy[i])
            print(f"{i:>4} [{seg_of.get(i, '?'):>15}]  {sim_xy[i,0]:>8.3f} {sim_xy[i,1]:>8.3f}   "
                  f"{real_xy[i,0]:>8.3f} {real_xy[i,1]:>8.3f}   "
                  f"{np.linalg.norm(sim_disp[i]):>8.3f} {np.linalg.norm(real_disp[i]):>8.3f}   "
                  f"gap={gap:.3f}")
        final_gap = np.linalg.norm(sim_disp[n-1] - real_disp[n-1])
        per_step_gaps = np.linalg.norm(sim_xy[:n] - real_xy[:n], axis=1)
        mean_gap = float(np.mean(per_step_gaps))
        rms_gap = float(np.sqrt(np.mean(per_step_gaps ** 2)))
        print(f"\nfinal displacement gap (normalized units): {final_gap:.4f} "
              f"({final_gap*275.0:.1f} mm)")
        print(f"mean per-step position gap: {mean_gap:.4f} ({mean_gap*275.0:.1f} mm)")
        print(f"rms per-step position gap: {rms_gap:.4f} ({rms_gap*275.0:.1f} mm)")
        for name, (lo, hi) in zip(segment_names, zip(segment_bounds, segment_bounds[1:])):
            if hi >= n:
                continue
            seg_gap = np.linalg.norm((sim_xy[hi] - sim_xy[lo]) - (real_xy[hi] - real_xy[lo]))
            print(f"  segment '{name}' (steps {lo}-{hi}): sim-vs-real "
                  f"within-segment displacement gap = {seg_gap:.4f} ({seg_gap*275.0:.1f} mm)")
        return

    xy = run_sim(args) if args.mode == "sim" else run_real(args)
    out_path = output_dir / f"{args.mode}_xy_{args.regime}_{args.probe}.npy"
    np.save(out_path, xy)
    print(f"saved {len(xy)} positions to {out_path}")
    for i, pos in enumerate(xy):
        print(f"  step {i}: x={pos[0]:+.3f} y={pos[1]:+.3f}")


if __name__ == "__main__":
    main()
