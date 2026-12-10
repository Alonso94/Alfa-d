#!/usr/bin/env python
"""Regression lock for the Alfa-d real-world wrapper, hardware-free.

Pins the num_envs=1 observation/action dimension contract the algorithms depend
on, the wrapped-env sources those dimensions must be derivable from, and the
batch-shaping the agent applies. Run from the repo root:

    PYTHONPATH=<MIRACLE> .venv/bin/python tests/selftest_real_world_contract.py

(uses the mock arm and the static task layout; no hardware, no camera.)
"""
import os
import sys
import tempfile
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alfa_d.envs.real_world_env import RealWorldEnv
from alfa_d.agents.real_world_agent import RealWorldAgent

# The frozen dimension contract (quaternion rotation + semantics, padded qpos/
# qvel/action). Changing any of these changes the policy I/O and is out of scope.
_DIMS = dict(state_dim=25, action_dim=30, qpos_dim=30, qvel_dim=30,
             task_emb_dim=8, robot_emb_dim=8, action_type="continuous")


def _env():
    return RealWorldEnv(task="MoveToRegion", robot_type="continuous", arm=None)


def test_dim_contract():
    e = _env()
    for name, want in _DIMS.items():
        assert getattr(e, name) == want, f"{name}: {getattr(e, name)} != {want}"
    print(f"  [PASS] dimension contract holds ({_DIMS})")


def test_dims_derivable_at_construction():
    """The dims the wrapper hardcodes are recoverable from construction-time
    sources (documents the Stage-2 derivation; the robot *entity* is not built
    until reset, so robot_emb comes from SemanticEmbedding, not env._robot)."""
    from miracle.utils.semantic_embedding import SemanticEmbedding
    e = _env()
    assert e.qpos_dim == e.env.qpos_dim
    assert e.qvel_dim == e.env.qvel_dim
    assert e.task_emb_dim == len(e.env.task.embedding)
    assert e.robot_emb_dim == len(SemanticEmbedding.get_robot_embed("continuous"))
    print("  [PASS] qpos/qvel from env; task/robot emb from task + SemanticEmbedding")


def test_batch_shaping():
    b = RealWorldAgent._batch
    assert b(np.zeros(30)).shape == (1, 30)                 # 1-D action -> num_envs=1
    assert b(np.zeros((1, 30))).shape == (1, 30)            # already batched -> unchanged
    assert tuple(b(torch.tensor(1.0)).shape) == (1,)        # 0-D value -> (1,)
    assert tuple(b(torch.zeros(30)).shape) == (30,)         # 1-D tensor -> unchanged
    print("  [PASS] _batch adds the num_envs=1 dimension only where needed")


def test_coordinate_basis_contract():
    """MIRACLE commands and robot-interface commands differ by one explicit,
    invertible 90-degree basis conversion (never by the task robot yaw)."""
    from miracle.real_world.real_world_env import _miracle_to_raw, _raw_to_miracle

    assert _miracle_to_raw(1.0, 0.0) == (0.0, -1.0)
    assert _miracle_to_raw(0.0, 1.0) == (1.0, -0.0)
    for xy in ((1.0, 0.0), (0.0, 1.0), (-0.3, 0.7)):
        np.testing.assert_allclose(_raw_to_miracle(*_miracle_to_raw(*xy)), xy)
    print("  [PASS] MIRACLE<->robot basis map is explicit and exactly invertible")


def test_masked_robot_token_and_demo_contract():
    """Sim, real, and demonstrations expose only robot x/y under masked_xy_v1."""
    from miracle.entities.base import canonicalize_robot_token
    from miracle.tasks.base import BaseTask

    sim = np.arange(14, dtype=float)
    real = np.arange(14, dtype=float)[::-1]
    sim[:2] = real[:2] = (0.25, -0.5)
    canonical_sim = canonicalize_robot_token(sim)
    canonical_real = canonicalize_robot_token(real)
    np.testing.assert_array_equal(canonical_sim, canonical_real)

    identity_quaternion_token = np.array([
        0.25, -0.5, 0.05, 1.0, 0.0, 0.0, 0.0, 0.075, 0.075,
    ])
    robot_raw = np.array([
        0.25, -0.5, 0.9,
        0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        0.2, 0.3,
    ])
    shape_raw = np.array([
        -0.1, 0.2, 0.4,
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
        0.1, 0.1,
    ])
    holder = SimpleNamespace(
        demo_keys=["square_red_0", "robot"], demo_robot_key="robot"
    )
    trajectory = [
        {"square_red_0": shape_raw, "robot": robot_raw},
        {"square_red_0": shape_raw, "robot": robot_raw},
    ]
    processed = BaseTask.process_obs(
        holder, trajectory, add_semantics=False,
        rotation_representation="quaternion", canonicalize_robot=True,
    )
    assert processed.shape == (2, 2, 9)
    np.testing.assert_array_equal(processed[:, 1], [identity_quaternion_token] * 2)
    print("  [PASS] sim/real tokens match and demo robot rows obey masked_xy_v1")


def test_episode_integrity_on_fault():
    """A hardware/perception fault mid-step ends the episode with the transition
    marked invalid (so the PPO update drops it), instead of crashing the run."""
    e = _env()
    e.reset()
    def boom(action):
        raise RuntimeError("communication_constraints_violation")
    e.env.step = boom                                       # inject a control fault
    obs, reward, terminated, truncated, info = e.step(e.sample_action())
    assert info.get("valid") is False, info
    assert info.get("fault") == "communication", info
    assert bool(terminated[0]) and bool(truncated[0]), (terminated, truncated)
    assert obs["observation"].shape == e._last_obs["observation"].shape
    print("  [PASS] a step fault ends the episode + marks the transition invalid")


def test_recorded_trial_trajectory_and_plot():
    """record_trials keeps reset through terminal states and the agent plots them."""
    e = _env()
    try:
        policy = lambda obs, info: np.zeros((1, e.action_dim), dtype=np.float32)
        _, trials = e.rollout(policy, num_evaluations=1, max_steps=2,
                              record_trials=True)
        trial = trials[0]
        states = trial["_trajectory_states"]
        assert states.shape[0] == trial["num_steps"] + 1
        assert states.shape[1] == len(trial["entity_names"])
        assert states.shape[2] == e.state_dim
        assert trial["entity_names"][trial["robot_entity_index"]] == "robot"

        with tempfile.TemporaryDirectory() as tmp:
            agent = object.__new__(RealWorldAgent)
            agent.seed = 3
            agent.evaluation_counter = 0
            agent.interaction_steps = 0
            agent._result_dir = lambda robot, task, variant: tmp
            path = agent._save_trial_trajectory_plot(
                states, trial, robot="continuous", task="MoveToRegion", variant="Demo")
            assert Path(path).is_file()
            assert Path(path).stat().st_size > 0
            state_path = Path(path).with_suffix(".states.npz")
            assert state_path.is_file()
            saved = np.load(state_path)
            np.testing.assert_array_equal(saved["states"], states)
    finally:
        e.close()
    print("  [PASS] record_trials captures T+1 states and writes one trajectory PNG")


def main():
    test_dim_contract()
    test_dims_derivable_at_construction()
    test_batch_shaping()
    test_coordinate_basis_contract()
    test_masked_robot_token_and_demo_contract()
    test_episode_integrity_on_fault()
    test_recorded_trial_trajectory_and_plot()
    print("Real-world contract self-test PASSED.")


if __name__ == "__main__":
    main()
