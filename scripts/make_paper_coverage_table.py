#!/usr/bin/env python
"""Object-interaction coverage: how often a transition moves an object, in the
demonstrations versus under uniform random actions on each benchmark body.

An action-labelling method (LABCO) fits its inverse model on learner transitions and
then labels demonstration transitions with it. When demonstrations move objects far
more often than learner exploration does, most demonstrated transitions fall in a
region the inverse model has rarely seen. This script measures that mismatch; it
trains nothing.

A transition is object-moving when any non-robot entity (objects; goal regions never
move) changes position by more than --threshold metres between consecutive states.
The robot is the entity whose semantic one-hot is ROBOT_SEMANTIC. Positions in both
demonstrations and live observations are rounded to 1 mm, so the default 2 mm
threshold sits above rounding and settling jitter; --threshold_check repeats the count
at a second threshold to show the result does not hinge on it.

    uv run python scripts/make_paper_coverage_table.py --episodes 100
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

TASKS = ["MoveToRegion", "FixColour", "MoveToCorner", "MakeLine"]
ROBOTS = ["discrete", "continuous", "panda"]
# pointmass is the proxy body used for physical deployment and for the LABCO coverage
# intervention; it is canonicalised exactly as run_job.build_agent does.
EXPLORATION_BODIES = ROBOTS + ["pointmass"]
ROBOT_SEMANTIC = 5          # index of the robot class in the 16-d semantic one-hot
SEMANTIC_OFFSET = 9         # xyz (3) + quaternion (4) + size (2)
OUT_DIR = REPO / "artifacts/results/miracle_paper/coverage"


def object_moving(states, thresholds):
    """states: [T, E, D] for one trajectory -> {threshold: (n_moving, n_transitions)}."""
    robot = states[0, :, SEMANTIC_OFFSET:].argmax(-1) == ROBOT_SEMANTIC
    step = np.abs(np.diff(states[:, ~robot, :3], axis=0)).max(axis=(1, 2)) if (~robot).any() \
        else np.zeros(len(states) - 1)
    return {t: (int((step > t).sum()), len(step)) for t in thresholds}


def demo_coverage(task_name, thresholds):
    import gymnasium as gym
    import miracle  # noqa: F401  (registers Miracle-v0)
    env = gym.make("Miracle-v0", tasks=[task_name], robot_types=[ROBOTS[0]],
                   rotation_representation="quaternion")
    obs, _ = env.unwrapped.tasks[task_name].load_demos(
        rotation_representation="quaternion", add_semantics=True, canonicalize_robot=False)
    env.close()
    totals = {t: [0, 0] for t in thresholds}
    for trajectory in obs:
        for t, (moving, n) in object_moving(np.asarray(trajectory), thresholds).items():
            totals[t][0] += moving
            totals[t][1] += n
    return totals


def random_coverage(task_name, robot, episodes, seed, thresholds):
    from alfa_d.envs.miracle_env import MiracleEnv
    from miracle import ENV_CONFIGS
    np.random.seed(seed)  # make_vec_env draws the sub-env seeds from the global RNG
    env = MiracleEnv(tasks=[task_name], robot_types=[robot], rotation_representation="quaternion",
                     canonicalize_robot=(robot == "pointmass"))
    env.env.action_space.seed(seed)  # random actions must be reproducible, not only resets
    options = {"task_name": task_name, "robot_type": robot,
               "variant_config": ENV_CONFIGS[task_name]["variants"]["Demo"]}
    totals = {t: [0, 0] for t in thresholds}
    for batch in range(int(np.ceil(episodes / env.num_envs))):
        obs, _ = env.reset(options=options, seed=[seed + batch * env.num_envs + i
                                                  for i in range(env.num_envs)])
        frames = [obs["observation"][:, -1]]
        done = np.zeros(env.num_envs, dtype=bool)
        while not done.all():
            obs, _, terminated, truncated, _ = env.step(env.env.action_space.sample())
            done = terminated | truncated
            if not done.all():
                frames.append(obs["observation"][:, -1])
        env.step(env.env.action_space.sample())  # consume the NEXT_STEP autoreset
        states = np.stack(frames, axis=1)        # [num_envs, T, E, D]
        for trajectory in states:
            for t, (moving, n) in object_moving(trajectory, thresholds).items():
                totals[t][0] += moving
                totals[t][1] += n
    env.close()
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=100, help="random-action episodes per (task, body)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.002)
    parser.add_argument("--threshold_check", type=float, default=0.005)
    args = parser.parse_args()
    thresholds = [args.threshold, args.threshold_check]

    rows = []
    for task_name in TASKS:
        for t, (moving, n) in demo_coverage(task_name, thresholds).items():
            rows.append({"task": task_name, "source": "demo", "robot": "", "threshold": t,
                         "moving": moving, "transitions": n, "fraction": moving / max(n, 1)})
        for robot in EXPLORATION_BODIES:
            for t, (moving, n) in random_coverage(task_name, robot, args.episodes,
                                                  args.seed, thresholds).items():
                rows.append({"task": task_name, "source": "random", "robot": robot, "threshold": t,
                             "moving": moving, "transitions": n, "fraction": moving / max(n, 1)})
            print(f"{task_name:13} {robot:10} done", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "coverage.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def frac(task, source, robot, t):
        return next(r["fraction"] for r in rows if r["task"] == task and r["source"] == source
                    and r["robot"] == robot and r["threshold"] == t)

    lines = [
        "% Auto-generated by scripts/make_paper_coverage_table.py",
        f"% object-moving: a non-robot entity moves > {args.threshold * 1000:g} mm between states;"
        f" random: {args.episodes} uniform-random episodes per (task, body), Demo resets, seed {args.seed}",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{\textbf{Random actions}} \\",
        r"\cmidrule(lr){3-6}",
        r"\textbf{Task} & \textbf{Demos} & Disc. & Cont. & Panda & Point mass \\",
        r"\midrule",
    ]
    for task_name in TASKS:
        cells = [frac(task_name, "demo", "", args.threshold)] + \
                [frac(task_name, "random", robot, args.threshold) for robot in EXPLORATION_BODIES]
        lines.append(rf"\textsc{{{task_name}}} & " + " & ".join(rf"{100 * c:.1f}\%" for c in cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_DIR / "coverage_table.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for r in rows:
        if r["threshold"] == args.threshold_check:
            print(f"check {r['threshold'] * 1000:g} mm: {r['task']:13} {r['source']:6} {r['robot']:10} "
                  f"{100 * r['fraction']:.1f}%")


if __name__ == "__main__":
    main()
