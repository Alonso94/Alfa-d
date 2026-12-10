#!/usr/bin/env python
"""Replay recorded physical FixColour resets in the point-mass proxy.

Each deployed checkpoint (``checkpoints/handoff``) is rolled out deterministically in
the proxy from the initial states its own physical trials started from
(``achieved_reset_state`` in the trial records), so the simulated physics, not only the
policy input, starts from the measured scene. Arms:

  nominal   the simulated Demo reset (reference)
  full      measured object positions and yaw, and measured robot position
  position  measured object and robot positions, nominal object yaw
  yaw       measured object yaw, nominal positions

Goal regions keep their simulated poses. Scores follow the benchmark rule (highest score
reached in the episode, ``score_ever``) and the terminal score is kept alongside. The
replay keeps simulated dynamics and perception, so it shows whether the measured reset
state reduces proxy success; it does not apportion the physical gap.

Two further modes use the same records:

  --mode sampled  draws ``--n_samples`` resets per checkpoint from a distribution fitted to
                  all recorded FixColour resets (per-entity Gaussian position offsets from the
                  nominal reset; object yaw resampled from that object's recorded yaws), the
                  same draws for every checkpoint. Draws are IID per episode and per entity,
                  so the rig's session-persistent yaw and any inter-object correlation are
                  not modelled.
  --mode onestep  teacher-forces the proxy along each physical trajectory: at every recorded
                  state s_t (with the recorded frame history as policy input) the proxy is
                  reset to s_t, steps ``--horizon`` actions of the policy, and the result is
                  compared with the recorded s_{t+horizon}. Velocities and the attractor
                  target restart from rest, so robot errors include the attractor lag;
                  object errors on steps where the physical object moved measure contact.
                  Because of the restart, ``actreplay`` is the cleaner dynamics test.
  --mode actreplay starts the proxy at the recorded initial state and applies, open loop,
                  the actions the policy produces on the recorded physical observations, so
                  the proxy's dynamics run uninterrupted. Robot divergence then reflects
                  actuation, object divergence contact, and ``sim_score_ever`` says whether
                  the physically executed action sequence succeeds in the proxy.

Requires MIRACLE's ``reset_poses`` reset option. CPU forward rollouts only.

    uv run python scripts/replay_physical_resets.py --algos GAIFO --stages Demo \\
        --seeds 0 --max_trials 3          # validation subset
    uv run python scripts/replay_physical_resets.py   # all 30 checkpoints
"""

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

ALGOS = ["PPO", "LAPO", "LABCO", "GAIFO", "SMODICE"]
ENCODER = {"LABCO": "attention_sum", "LAPO": "attention_sum"}   # as probe_reset_sensitivity.py
STAGES = {"Demo": "eval_Demo", "jitter": "eval_jitter"}
ARMS = ["nominal", "full", "position", "yaw"]
DATA = REPO / "benchmark_results/real_world/single/realrobot/FixColour/Demo"
OBJECTS = [3, 4, 5]                 # shape rows in FixColour
ROBOT = 6


def yaw(row):
    """Planar yaw of quaternion columns 3:7 (w, x, y, z)."""
    return float(2 * np.arctan2(row[6], row[3]))


def reset_poses(arm, record):
    if arm == "nominal":
        return None
    poses = {}
    for i in OBJECTS:
        x, y = (float(record[i, 0]), float(record[i, 1])) if arm in ("full", "position") else (None, None)
        poses[i] = (x, y, yaw(record[i]) if arm in ("full", "yaw") else None)
    if arm in ("full", "position"):
        poses[ROBOT] = (float(record[ROBOT, 0]), float(record[ROBOT, 1]), None)
    return poses


HALF_WIDTH_MM = 275.0
SYMMETRY = {"square": 4, "pentagon": 5}   # rotational symmetry order by shape name


def all_poses(state):
    """reset_poses that place every movable entity (objects and robot) at ``state``."""
    poses = {i: (float(state[i, 0]), float(state[i, 1]), yaw(state[i])) for i in OBJECTS}
    poses[ROBOT] = (float(state[ROBOT, 0]), float(state[ROBOT, 1]), None)
    return poses


def fit_reset_distribution(records, nominal):
    """Per-entity Gaussian position offsets and per-object empirical yaws."""
    rows = OBJECTS + [ROBOT]
    offsets = {i: records[:, i, :2] - nominal[i, :2] for i in rows}
    return {"mean": {i: offsets[i].mean(0) for i in rows},
            "cov": {i: np.cov(offsets[i].T) for i in rows},
            "yaws": {i: np.array([yaw(r) for r in records[:, i]]) for i in OBJECTS}}


def sample_poses(dist, nominal, rng):
    poses = {}
    for i in OBJECTS + [ROBOT]:
        x, y = nominal[i, :2] + rng.multivariate_normal(dist["mean"][i], dist["cov"][i])
        poses[i] = (float(x), float(y), float(rng.choice(dist["yaws"][i])) if i in OBJECTS else None)
    return poses


def wrapped(angle, order=1):
    period = 2 * np.pi / order
    return float(np.abs((angle + period / 2) % period - period / 2))


def state_errors(sim, real, names, moved):
    row = {"robot_err_mm": float(np.linalg.norm(sim[ROBOT, :2] - real[ROBOT, :2]) * HALF_WIDTH_MM),
           "physical_object_moved": bool(moved.any())}
    for k, i in enumerate(OBJECTS):
        order = next((n for shape, n in SYMMETRY.items() if shape in names[i]), 1)
        row[f"obj{k}_err_mm"] = float(np.linalg.norm(sim[i, :2] - real[i, :2]) * HALF_WIDTH_MM)
        row[f"obj{k}_yaw_err_deg"] = float(np.degrees(wrapped(yaw(sim[i]) - yaw(real[i]), order)))
        row[f"obj{k}_moved"] = bool(moved[k])
    return row


def recorded_frames(obs, states, t, stack):
    frames = np.asarray(obs["observation"]).copy()
    frames[0] = np.stack([states[max(0, t - k)] for k in range(stack - 1, -1, -1)])
    return dict(obs, observation=frames)


def object_moved(states, t0, t1):
    return np.linalg.norm(states[t1, OBJECTS, :2] - states[t0, OBJECTS, :2], axis=-1) * HALF_WIDTH_MM > 2.0


def action_replay(agent, base, seed, states, names, stack):
    """Open-loop proxy rollout of the actions computed on the recorded observations."""
    obs, infos = agent.env.reset(options=dict(base, reset_poses=all_poses(states[0])), seed=seed)
    out, scores = [], []
    for t in range(len(states) - 1):
        action = np.atleast_2d(np.asarray(agent(recorded_frames(obs, states, t, stack), infos)))
        obs, _, _, _, infos = agent.env.step(action)
        scores.append(float(np.asarray(infos["raw_eval_score"]).reshape(-1)[0]))
        sim = np.asarray(obs["observation"])[0, -1]
        out.append({"t": t, **state_errors(sim, states[t + 1], names, object_moved(states, t, t + 1))})
    return out, max(scores), scores[-1]


def onestep_errors(agent, base, seed, states, names, horizon, stack):
    """Teacher-forced proxy prediction along one recorded trajectory."""
    out = []
    for t in range(len(states) - horizon):
        obs, infos = agent.env.reset(options=dict(base, reset_poses=all_poses(states[t])), seed=seed)
        obs = recorded_frames(obs, states, t, stack)
        for _ in range(horizon):
            obs, _, _, _, infos = agent.env.step(np.atleast_2d(np.asarray(agent(obs, infos))))
        sim = np.asarray(obs["observation"])[0, -1]
        out.append({"t": t, **state_errors(sim, states[t + horizon], names,
                                           object_moved(states, t, t + horizon))})
    return out


def rollout(agent, options, seed, max_steps):
    obs, infos = agent.env.reset(options=options, seed=seed)
    initial = np.asarray(obs["observation"])[0, -1].copy()
    scores = []
    for _ in range(max_steps):
        actions = np.atleast_2d(np.asarray(agent(obs, infos)))   # one-env vector batch
        obs, _, terminated, truncated, infos = agent.env.step(actions)
        scores.append(float(np.asarray(infos["raw_eval_score"]).reshape(-1)[0]))
        if np.asarray(terminated).any() or np.asarray(truncated).any():
            break
    return max(scores), scores[-1], len(scores), initial


def load_states(trial):
    """Recorded physical states; records name the rig's benchmark_results path."""
    path = REPO / "benchmark_results" / trial["trajectory_states"].split("benchmark_results/", 1)[1]
    return np.asarray(np.load(path)["states"], np.float32)


def git_rev(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algos", nargs="+", default=ALGOS)
    parser.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    parser.add_argument("--mode", default="replay", choices=["replay", "sampled", "onestep", "actreplay"])
    parser.add_argument("--n_samples", type=int, default=50, help="sampled mode: resets per checkpoint")
    parser.add_argument("--sample_seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=1, help="onestep mode: steps per prediction")
    parser.add_argument("--max_trials", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=50, help="physical episodes ran 50 steps")
    parser.add_argument("--checkpoints", default=str(REPO / "checkpoints/handoff"))
    parser.add_argument("--out", default=None,
                        help="default: artifacts/results/miracle_paper/reset_{mode}.csv")
    args = parser.parse_args()
    args.out = args.out or str(REPO / f"artifacts/results/miracle_paper/reset_{args.mode}.csv")

    import wandb
    import alfa_d
    from miracle import ENV_CONFIGS

    base = {"task_name": "FixColour", "robot_type": "pointmass",
            "variant_config": ENV_CONFIGS["FixColour"]["variants"]["Demo"]}
    rows, dist = [], None
    all_records = np.asarray([json.loads(l)["achieved_reset_state"]
                              for p in sorted(DATA.glob("*/*/eval_*/*.trials.jsonl"))
                              if p.parent.name in STAGES.values()
                              for l in p.read_text().splitlines()], np.float32)
    for algo in args.algos:
        encoder = ENCODER.get(algo, "attention_conditioning")
        agent = alfa_d.MiracleAgent(
            tasks=["FixColour"], robot_types=["pointmass"], seed=0, encoder=encoder,
            mode="single", num_envs=1, use_wandb=False, reward_mode="none", dense_reward=False,
            canonicalize_robot=True,
            benchmark_protocol_override={"interaction_budget": 1, "eval_interval": 1,
                                         "num_evaluations": 1, "eval_variant": ["Demo"]})
        algorithm = alfa_d.ALGORITHMS[algo](agent)
        env_seed = agent.env.eval_seeds(0)
        try:
            for stage in args.stages:
                for seed in args.seeds:
                    ckpt = Path(args.checkpoints) / f"FixColour_{algo}_{stage}_seed{seed}.best.pt"
                    agent.load_policy(ckpt, strict=True)
                    algorithm.eval()
                    agent._eval_deterministic = True
                    path = DATA / algo / encoder / STAGES[stage] / f"{seed}.trials.jsonl"
                    trials = [json.loads(l) for l in path.read_text().splitlines()][:args.max_trials]
                    key = {"algorithm": algo, "stage": stage, "seed": seed}
                    if args.mode == "sampled":
                        if dist is None:
                            obs, _ = agent.env.reset(options=base, seed=env_seed)
                            nominal = np.asarray(obs["observation"])[0, -1]
                            dist = fit_reset_distribution(all_records, nominal)
                        rng = np.random.default_rng(args.sample_seed)   # same draws for every checkpoint
                        for k in range(args.n_samples):
                            options = dict(base, reset_poses=sample_poses(dist, nominal, rng))
                            ever, terminal, steps, _ = rollout(agent, options, env_seed, args.max_steps)
                            rows.append({**key, "sample": k, "sim_score_ever": ever,
                                         "sim_score_terminal": terminal, "steps": steps})
                        print(algo, stage, seed, "sampled mean",
                              np.mean([r["sim_score_ever"] for r in rows[-args.n_samples:]]), flush=True)
                        continue
                    if args.mode == "actreplay":
                        stack = np.asarray(agent.env.reset(options=base, seed=env_seed)[0]["observation"]).shape[1]
                        for trial in trials:
                            states = load_states(trial)
                            steps_rows, ever, terminal = action_replay(agent, base, env_seed, states,
                                                                       trial["entity_names"], stack)
                            info = {**key, "trial_idx": trial["trial_idx"],
                                    "sim_score_ever": ever, "sim_score_terminal": terminal,
                                    "physical_score_ever": trial["score_ever_max"],
                                    "physical_score_terminal": trial["score_terminal"]}
                            rows.extend({**info, **r} for r in steps_rows)
                            print(algo, stage, seed, trial["trial_idx"], "actreplay sim", ever,
                                  "physical", trial["score_ever_max"], flush=True)
                        continue
                    if args.mode == "onestep":
                        stack = np.asarray(agent.env.reset(options=base, seed=env_seed)[0]["observation"]).shape[1]
                        for trial in trials:
                            states = load_states(trial)
                            for r in onestep_errors(agent, base, env_seed, states, trial["entity_names"],
                                                    args.horizon, stack):
                                rows.append({**key, "trial_idx": trial["trial_idx"],
                                             "physical_score_ever": trial["score_ever_max"], **r})
                            print(algo, stage, seed, trial["trial_idx"], "onestep done", flush=True)
                        continue
                    for trial in trials:
                        record = np.asarray(trial["achieved_reset_state"], dtype=np.float32)
                        for arm in args.arms:
                            options = dict(base, reset_poses=reset_poses(arm, record))
                            ever, terminal, steps, initial = rollout(agent, options, env_seed, args.max_steps)
                            rows.append({
                                "algorithm": algo, "stage": stage, "seed": seed,
                                "trial_idx": trial["trial_idx"], "arm": arm,
                                "sim_score_ever": ever, "sim_score_terminal": terminal, "steps": steps,
                                "init_obj_err": float(np.abs(initial[OBJECTS, :2] - record[OBJECTS, :2]).max())
                                if arm in ("full", "position") else None,
                                "physical_score_ever": trial["score_ever_max"],
                                "physical_score_terminal": trial["score_terminal"]})
                        print(algo, stage, seed, trial["trial_idx"],
                              {r["arm"]: r["sim_score_ever"] for r in rows[-len(args.arms):]},
                              "physical", trial["score_ever_max"], flush=True)
        finally:
            agent._eval_deterministic = False
            agent.results = {}   # close() would otherwise save an eval curve into benchmark_results
            agent.close()
            wandb.finish()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out.with_suffix(".metadata.json").write_text(json.dumps({
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "alfa_d_revision": git_rev(REPO), "miracle_revision": git_rev(REPO.parent / "MIRACLE"),
        "requires": "MIRACLE reset_poses option (tasks/base.py, base_env.py, miracle_gym.py)",
        "args": vars(args), "records": str(DATA.relative_to(REPO))}, indent=2))
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
