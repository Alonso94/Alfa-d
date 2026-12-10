import os
import time
import imageio
import numpy as np
from collections import deque

import gymnasium as gym
from torch.utils.data import DataLoader

from miracle import RealWorldMiracleEnv, DictPoseProvider, ENV_CONFIGS
from miracle import tasks as miracle_tasks
from miracle.utils.semantic_embedding import SemanticEmbedding

from alfa_d.data import TrajBuffer, StepBuffer
from .utils import DatasetFromList

class RealWorldEnv:
    """Real-world Miracle environment: a single, non-vectorized physical arena.

    Drives one RealWorldMiracleEnv and exposes the same interface the alfa-d
    agent expects from a simulator environment. Object poses come from
    `perception` (a miracle.real_world.perception.Perception around a camera) or
    an explicit `pose_provider` (tests/replay; defaults to the static task
    layout); actions are executed by `robot_controller` (a FrankaInterface /
    XArmInterface) when attached. Observations are framestacked and given a
    leading batch dimension so the algorithms see num_envs=1 shapes.
    """
    def __init__(self, task, robot_type, num_envs=1, frame_stack=4, pose_provider=None,
                 robot_controller=None, perception=None, variant='Demo',
                 arm=None, camera=None, camera_serial=None, stereo=False,
                 wrist=None, robot_config=None, confirm_placement=True, **kwargs):
        self.tasks = [task]
        self.robots = [robot_type]
        self.num_envs = 1
        # Opt-in per-trial recording (base.py checks this attribute): a physical
        # trial cannot be forced to a specific pose, so what's recorded here is
        # the requested task VARIANT plus the perceived post-reset entity state
        # actually achieved -- an audit trail, not literal reset replay.
        self.record_trials = True
        self.recorder = None    # optional RolloutRecorder: video + timestamped step log
        self.fault_stats = {}   # per-(robot,task,variant) fault rates from the last evaluate()
        self.frame_stack = frame_stack
        self.stacked_frames = False
        self.env_name = 'Miracle-Real-v0'
        self.variant = variant
        self.add_semantics = kwargs.get('add_semantics', True)
        self.rotation_representation = kwargs.get('rotation_representation', 'quaternion')
        self.dense_reward = kwargs.get('dense_reward', False)
        self.canonicalize_robot = kwargs.get('canonicalize_robot', True)
        self.env_kwargs = dict(tasks=self.tasks, robot_types=self.robots,
                               add_semantics=self.add_semantics,
                               rotation_representation=self.rotation_representation,
                               dense_reward=self.dense_reward)
        self.max_episode_steps = kwargs.get('max_episode_steps', 50)
        self.task_objects = {
            task: getattr(miracle_tasks, task)(max_episode_steps=self.max_episode_steps, rand_dynamics=False)
            for task in self.tasks
        }
        # Explicit hardware wiring: arm=None -> mock (integrates actions), else the
        # real interface (driver kind from robot.yaml). Camera/wrist only when asked.
        hw = dict(
            robot=arm or 'franka',
            mock=arm is None,
            source=(f"{camera}:{camera_serial}" if camera and camera_serial
                    else camera),
            wrist=(wrist if arm is not None else None),
            stereo=stereo,
            confirm_placement=confirm_placement,
        )
        if robot_config:
            hw['config'] = robot_config
        self.env = RealWorldMiracleEnv(
            task=task,
            robot_type=robot_type,
            pose_provider=pose_provider or (DictPoseProvider({}) if (perception is None and camera is None) else None),
            add_semantics=self.add_semantics,
            rotation_representation=self.rotation_representation,
            dense_reward=self.dense_reward,
            **hw,
        )
        if perception is not None:
            self.env.set_perception(perception)
        if robot_controller is not None:
            self.env.set_robot(robot_controller)

        # Dims derived from the wrapped env (robot entity isn't built until reset,
        # so its embedding comes from the shared table).
        self.state_dim = 3 + (4 if self.rotation_representation == 'quaternion' else 9) + 2
        self.state_dim += 16 if self.add_semantics else 0
        self.qpos_dim = self.env.qpos_dim
        self.qvel_dim = self.env.qvel_dim
        self.task_emb_dim = len(self.task_objects[self.tasks[0]].embedding)
        self.robot_emb_dim = len(SemanticEmbedding.get_robot_embed(robot_type))
        self.action_dim = 30                # MIRACLE padded action width (miracle_gym.max_action_dim)
        self.action_type = 'continuous'
        self.frames = None
        self._last_obs = None               # last good obs, reused if a step faults

    # observation handling
    def _format_obs(self, obs, reset):
        frame = np.asarray(obs['observation'], dtype=np.float32)
        if reset:
            self.frames = deque([frame] * self.frame_stack, maxlen=self.frame_stack)
        else:
            self.frames.append(frame)
        return {
            'observation': np.stack(self.frames)[None],
            'task_embedding': np.asarray(obs['task_embedding'], dtype=np.float32)[None],
            'robot_embedding': np.asarray(obs['robot_embedding'], dtype=np.float32)[None],
            'qpos': np.asarray(obs['qpos'], dtype=np.float32)[None],
            'qvel': np.asarray(obs['qvel'], dtype=np.float32)[None],
        }

    def _format_info(self, info):
        info['eval_score'] = np.array([info['eval_score']], dtype=np.float32)
        # MIRACLE's real-world env does not threshold eval_score (unlike sim's
        # base_env.py), so it is already the raw graduated score.
        info['raw_eval_score'] = info['eval_score']
        info['robot_action_dim'] = np.array([info['robot_action_dim']], dtype=np.float32)
        return info

    def reset(self, options=None):
        task = options['task_name'] if options else self.tasks[0]
        robot = options['robot_type'] if options else self.robots[0]
        variant_config = options['variant_config'] if options else ENV_CONFIGS[task]['variants'][self.variant]
        self.task_objects[task].set_variant(variant_config)
        self.env.register_task(self.task_objects[task], robot)
        obs, info = self.env.reset()
        self._last_obs = self._format_obs(obs, True)
        return self._last_obs, self._format_info(info)

    def step(self, action):
        # First two dims are the planar command in [-1, 1] (a delta for
        # realrobot/attractor, an absolute target otherwise); clamp to the arena.
        action = np.clip(np.asarray(action)[0], -1.0, 1.0) if self.env.robot is not None else None
        try:
            obs, reward, terminated, truncated, info = self.env.step(action)
        except Exception as exc:
            return self._faulted_step(exc)
        out = (self._format_obs(obs, False), np.array([reward], dtype=np.float32),
               np.array([terminated], dtype=bool), np.array([truncated], dtype=bool),
               self._format_info(info))
        self._last_obs = out[0]
        return out

    def _faulted_step(self, exc):
        """Classify a mid-episode fault, recover the arm to a verified Idle, and end
        the episode with the transition marked invalid so the PPO update drops it."""
        try:
            from miracle.real_world.control import classify
            category = classify(exc).category.value
        except Exception:
            category = "unknown"
        print(f"  real-world step fault [{category}]: {type(exc).__name__}: {exc}")
        robot = getattr(self.env, "robot", None)
        if robot is not None:
            try:
                pause_and_verify = getattr(robot, "pause_and_verify", None)
                pause_and_verify() if pause_and_verify is not None else robot.recover()
            except Exception as e:
                print(f"  fault recovery also failed ({type(e).__name__}: {e})")
        obs = self._last_obs if self._last_obs is not None else self._zeros_obs()
        info = {"eval_score": np.array([0.0], dtype=np.float32),
                "raw_eval_score": np.array([0.0], dtype=np.float32),
                "robot_action_dim": np.array([0.0], dtype=np.float32),
                "valid": False, "fault": category}
        return (obs, np.array([0.0], dtype=np.float32),
                np.array([True], dtype=bool), np.array([True], dtype=bool), info)

    def _zeros_obs(self):
        return {
            'observation': np.zeros((1, self.frame_stack, 1, self.state_dim), np.float32),
            'task_embedding': np.zeros((1, self.task_emb_dim), np.float32),
            'robot_embedding': np.zeros((1, self.robot_emb_dim), np.float32),
            'qpos': np.zeros((1, self.qpos_dim), np.float32),
            'qvel': np.zeros((1, self.qvel_dim), np.float32),
        }

    def pause(self):
        """Drop the real arm to controller-Idle during compute phases (PPO
        updates etc.); RealWorldAgent calls this after every interact/evaluate.
        No-op when the underlying env has no robot."""
        pause = getattr(self.env, "pause", None)
        if pause is not None:
            pause()

    def resume(self):
        """Symmetric no-op: stepping auto-re-engages the controller."""
        resume = getattr(self.env, "resume", None)
        if resume is not None:
            resume()

    def render(self):
        return self.env.render(camera_name='film')

    def sample_action(self):
        return np.random.uniform(-1, 1, (self.num_envs, self.action_dim)).astype(np.float32)

    def close(self):
        self.env.close()

    # dataset (same actionless demos as the simulator)
    def create_dataset(self, num_transitions=4):
        temp_env = gym.make('Miracle-v0', **self.env_kwargs)
        observations, task_embs = [], []
        for task in temp_env.unwrapped.tasks.values():
            obs, task_emb = task.load_demos(
                rotation_representation=self.rotation_representation,
                add_semantics=self.add_semantics,
                canonicalize_robot=self.canonicalize_robot,
            )
            observations.extend(obs)
            task_embs.extend(task_emb)
        self.dataset = DatasetFromList(observations, task_embs, num_transitions)
        return self.dataset

    def create_dataloader(self, batch_size=32, num_transitions=4, **kwargs):
        if not hasattr(self, 'dataset'):
            self.create_dataset(num_transitions)
        return DataLoader(self.dataset, batch_size=batch_size, **kwargs)

    def create_offline_buffer(self):
        if not hasattr(self, 'dataset'):
            self.create_dataset()
        observations, task_emb = [], []
        for obs in self.dataset.observations:
            obs = np.array(obs, dtype=np.float32)[:, None].repeat(self.frame_stack, axis=1)
            for i in range(self.frame_stack):
                obs[:, i] = np.roll(obs[:, 0], i, axis=0)
            for i in range(self.frame_stack):
                obs[:i, i] = obs[0, 0]
            observations.append(np.flip(obs, axis=1).copy())
        next_observations = [obs[1:] for obs in observations]
        observations = [obs[:-1] for obs in observations]
        task_emb = [self.dataset.task_emb[i][None, :].repeat(len(obs), axis=0) for i, obs in enumerate(observations)]
        self.trajectory_buffer = TrajBuffer()
        self.step_buffer = StepBuffer()
        for obs, next_obs, task in zip(observations, next_observations, task_emb):
            self.trajectory_buffer.add_trajectory(observation=obs, next_observation=next_obs, task_embedding=task)
            self.step_buffer.add_trajectory(observation=obs, next_observation=next_obs, task_embedding=task)
        return self.trajectory_buffer, self.step_buffer

    # evaluation
    def update_score(self, eval_score):
        self.scores = np.maximum(self.scores, eval_score)

    def _trajectory_entity_metadata(self):
        """Describe the entity rows in the exact order exposed to the policy."""
        entities = list(self.env._entities)
        names = list(self.env.get_state_obs())
        types = [type(entity).__name__ for entity in entities]
        robot_index = entities.index(self.env._robot)

        # Diagnostic tasks may deliberately permute observation rows. Keep plot
        # labels and the robot index aligned with the recorded state tensor.
        permutation = getattr(self.env.task, '_entity_perm', None)
        if permutation is not None:
            permutation = np.asarray(permutation, dtype=int).tolist()
            names = [names[index] for index in permutation]
            types = [types[index] for index in permutation]
            robot_index = permutation.index(robot_index)
        return names, types, robot_index

    def rollout(self, policy, num_evaluations=12, return_frames=False, max_steps=200, options=None,
                record_trials=False):
        episodes, all_scores, all_frames = 0, [], [] if return_frames else None
        trial_records = [] if record_trials else None
        while episodes < num_evaluations:
            if self.recorder is not None and self.recorder.done:
                break           # representative-video quota met: no more robot time
            t0 = time.time()
            if self.recorder is not None:
                self.recorder.reset_started()
            obs, infos = self.reset(options=options)
            if self.recorder is not None:
                self.recorder.reset_done(obs, *self._trajectory_entity_metadata())
            if return_frames:
                all_frames.append(self.render())
            self.scores = np.ones(self.num_envs, dtype=np.float32) * -1000
            # obs['observation'] is framestacked; the last frame is the state the
            # reset actually produced (the achieved, perceived entity layout).
            achieved_state = np.asarray(obs['observation'])[0, -1] if record_trials else None
            if record_trials:
                entity_names, entity_types, robot_entity_index = self._trajectory_entity_metadata()
                state_trace = [achieved_state.copy()]
            score_trace, faults = [], []
            dones, steps = [False], 0
            while not all(dones) and steps < max_steps:
                t_step = time.time_ns()
                actions = policy(obs, infos)
                obs, rewards, terminateds, truncateds, infos = self.step(actions)
                if self.recorder is not None:
                    self.recorder.step(actions, obs, rewards, infos, t_step)
                dones = terminateds | truncateds
                self.update_score(infos['eval_score'])
                if record_trials:
                    # Keep only the newest frame. This appends the post-action
                    # state, so a T-step trial has T+1 points including reset and
                    # terminal states.
                    state_trace.append(np.asarray(obs['observation'])[0, -1].copy())
                    score_trace.append(float(np.asarray(infos['eval_score']).reshape(-1)[0]))
                    fault = infos.get('fault') if isinstance(infos, dict) else None
                    if fault:
                        faults.append(fault)
                if return_frames:
                    all_frames.append(self.render())
                steps += 1
            episodes += self.num_envs
            all_scores.append(self.scores)
            if self.recorder is not None:
                self.recorder.trial_done({"eval_trial_idx": len(all_scores) - 1,
                                          "requested_variant": options.get('variant_config') if options else None})
            if record_trials:
                trial_records.append({
                    "trial_idx": len(trial_records),
                    "requested_variant": options.get('variant_config') if options else None,
                    "achieved_reset_state": achieved_state.tolist(),
                    "score_terminal": score_trace[-1] if score_trace else None,
                    "score_min": min(score_trace) if score_trace else None,
                    "score_ever_max": float(np.asarray(self.scores).reshape(-1)[0]),
                    "num_steps": steps,
                    "faults": faults,
                    "wall_time_s": time.time() - t0,
                    "entity_names": entity_names,
                    "entity_types": entity_types,
                    "robot_entity_index": robot_entity_index,
                    # Consumed by RealWorldAgent's plot writer and intentionally
                    # removed before the compact JSONL record is written.
                    "_trajectory_states": np.stack(state_trace),
                })
        all_scores = np.concatenate(all_scores)
        if record_trials:
            return (all_scores, trial_records)
        return (all_scores, all_frames) if return_frames else all_scores

    def evaluate(self, policy, num_evaluations=10, variants=['Demo'], return_trials=False):
        results = {}
        trial_records = {} if return_trials else None
        for robot in self.robots:
            results[robot] = {}
            if return_trials:
                trial_records[robot] = {}
            for task in self.tasks:
                results[robot][task] = {}
                if return_trials:
                    trial_records[robot][task] = {}
                task_configs = ENV_CONFIGS[task]['variants']
                for variant in (task_configs.keys() if variants == 'all' else variants):
                    options = {'task_name': task, 'robot_type': robot, 'variant_config': task_configs[variant]}
                    if return_trials:
                        scores, trials = self.rollout(policy, num_evaluations, options=options,
                                                        record_trials=True)
                        trial_records[robot][task][variant] = trials
                        score, stats = self._score_excluding_faults(trials)
                        self.fault_stats.setdefault(robot, {}).setdefault(task, {})[variant] = stats
                        results[robot][task][variant] = score
                    else:
                        scores = self.rollout(policy, num_evaluations, options=options)
                        results[robot][task][variant] = np.array(scores).mean()
        return (results, trial_records) if return_trials else results

    @staticmethod
    def _score_excluding_faults(trials):
        """Success mean over NON-faulted trials plus fault rates: a rig fault aborts with
        eval_score 0, which is otherwise indistinguishable from a task failure. NaN if all
        trials faulted, so a broken rig reads as no measurement rather than perfect failure."""
        n = len(trials)
        clean = [t["score_ever_max"] for t in trials if not t.get("faults")]
        faulted = [t for t in trials if t.get("faults")]
        kinds = {}
        for t in faulted:
            for f in t["faults"]:
                key = f.get("kind", str(f)) if isinstance(f, dict) else str(f)
                kinds[key] = kinds.get(key, 0) + 1
        stats = {
            "n_trials": n,
            "n_scored": len(clean),
            "n_faulted": len(faulted),
            "fault_rate": (len(faulted) / n) if n else 0.0,
            "fault_kinds": kinds,
        }
        score = float(np.mean(clean)) if clean else float("nan")
        return score, stats

    def record_videos(self, policy, num_episodes=1, save_dir='videos', label='video', variants=['Demo']):
        os.makedirs(save_dir, exist_ok=True)
        video_paths = []
        for robot in self.robots:
            for task in self.tasks:
                task_configs = ENV_CONFIGS[task]['variants']
                for variant in (task_configs.keys() if variants == 'all' else variants):
                    options = {'task_name': task, 'robot_type': robot, 'variant_config': task_configs[variant]}
                    _, frames = self.rollout(policy, num_evaluations=num_episodes, return_frames=True, max_steps=200, options=options)
                    if frames:
                        folder = os.path.join(save_dir, f"{robot}/{task}/{variant}")
                        os.makedirs(folder, exist_ok=True)
                        path = os.path.join(folder, f"{label}.mp4")
                        imageio.mimsave(path, frames, fps=15)
                        video_paths.append(path)
        return video_paths
