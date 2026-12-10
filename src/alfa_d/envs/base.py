import os
import imageio
import numpy as np
from torch.utils.data import DataLoader

from alfa_d.data import TrajBuffer, StepBuffer

from .utils import make_vec_env

class BaseEnvironment:
    """Base wrapper providing common functionality for all environments."""
    
    def __init__(self, num_envs=4, frame_stack=1, **kwargs):
        env_spec = self._get_env_spec()
        env_wrappers = self._get_env_wrappers()
        vector_wrappers = self._get_vec_wrappers()
        self.env = make_vec_env(
            env_spec=env_spec,
            num_envs=num_envs,
            frame_stack=frame_stack,
            env_wrappers=env_wrappers,
            vec_wrappers=vector_wrappers,
            render_mode = 'rgb_array',
            **kwargs
        )
        self.env_name = env_spec.id if hasattr(env_spec, 'id') else env_spec
        self.num_envs = num_envs
        self.frame_stack = frame_stack
        self.eval_seed_base = 1_000_000   # offset by run seed in BaseAgent; see eval_seeds
        # set environment properties
        obs_space = self.env.observation_space['observation']
        if obs_space.shape is None:
            if hasattr(obs_space[0], 'feature_space'):
                obs_space = obs_space[0].feature_space
            else:
                obs_space = obs_space[0][0].feature_space
        self.state_dim = obs_space.shape[-1]
        self.task_emb_dim = self.env.observation_space['task_embedding'].shape[-1]
        self.robot_emb_dim = self.env.observation_space['robot_embedding'].shape[-1]
        self.qpos_dim = self.env.observation_space['qpos'].shape[-1] if 'qpos' in self.env.observation_space.keys() else 1
        self.qvel_dim = self.env.observation_space['qvel'].shape[-1] if 'qvel' in self.env.observation_space.keys() else 1
        self.action_dim = self.env.action_space.shape[-1] if hasattr(self.env.action_space, 'shape') else self.env.action_space.n
        self.action_type = 'continuous' if hasattr(self.env.action_space, 'shape') else 'discrete'
        self.stacked_frames = False

    def _get_env_spec(self):
        """Get environment specification."""
        raise NotImplementedError("Subclasses must implement _get_env_spec method.")
    
    def _get_env_wrappers(self):
        """Get environment wrappers."""
        return []

    def _get_vec_wrappers(self):
        """Get vectorized environment wrappers."""
        return []

    # Standardized methods for environment interaction
    def reset(self, options=None, seed=None):
        """Reset; `seed` is a per-sub-env list. Evaluation passes a fixed list so every
        eval point and algorithm draws the same layouts (paired); training passes None."""
        return self.env.reset(seed=seed, options=options)

    def eval_seeds(self, pass_idx: int = 0):
        """Fixed eval reset seeds for one rollout pass; later passes use a fresh block."""
        start = self.eval_seed_base + pass_idx * self.num_envs
        return [start + i for i in range(self.num_envs)]

    def step(self, action):
        """Step environment and return standardized results."""
        return self.env.step(action)
    
    def render(self):
        """Render environment."""
        return self.env.render()[0]
    
    def close(self):
        """Close environment."""
        self.env.close()

    def sample_action(self):
        """Sample a random action from the environment's action space."""
        return self.env.action_space.sample()
    
    # dataset methods
    def create_dataset(self, num_transitions: int = 4):
        """ this should be overridden in subclasses to create a dataset from the environment """
        raise NotImplementedError("Subclasses must implement create_dataset method.")

    def create_dataloader(self, batch_size: int = 32, num_transitions: int = 4, **kwargs):
        if not hasattr(self, 'dataset'):
            self.create_dataset(num_transitions)
        return DataLoader(self.dataset, **kwargs)
    
    def create_offline_buffer(self):
        if not hasattr(self, 'dataset'):
            self.create_dataset()
        # create a trajectory buffer from the dataset
        observations = self.dataset.observations
        task_emb = self.dataset.task_emb
        if self.stacked_frames:
            next_observations = [obs[1:] for obs in observations]
            observations = [obs[:-1] for obs in observations]
            task_emb = [task[:-1] for task in task_emb]
        else:
            # create a framestack out of the one step observations
            observation = []
            for obs in self.dataset.observations:
                obs = np.array(obs, dtype=np.float32)[:,None].repeat(self.frame_stack, axis=1)
                for i in range(self.frame_stack):
                    obs[:, i] = np.roll(obs[:,0], i, axis=0)
                for i in range(self.frame_stack):
                    obs[:i, i] = obs[0, 0]
                obs = np.flip(obs, axis=1).copy()
                observation.append(obs)
            # create next observations
            next_observations = [obs[1:] for obs in observation]
            observations = [obs[:-1] for obs in observation]
            task_emb = [task_emb[i][None, :].repeat(len(obs), axis=0) for i, obs in enumerate(observations)]
        # create the trajectory buffer
        self.trajectory_buffer = TrajBuffer()
        self.step_buffer = StepBuffer()
        for obs, next_obs, task in zip(observations, next_observations, task_emb):
            self.trajectory_buffer.add_trajectory(
                observation=obs,
                next_observation=next_obs,
                task_embedding=task,
            )
            self.step_buffer.add_trajectory(
                observation=obs,
                next_observation=next_obs,
                task_embedding=task,
            )
        return self.trajectory_buffer, self.step_buffer
    
    def update_score(self, eval_score):
        """Update the evaluation score of the environment."""
        self.scores = np.maximum(self.scores, eval_score)

    #Evaluation methods
    def rollout(self, policy, num_evaluations=12, return_frames=False, max_steps=200, options=None):
        """
        Rollout for vectorized environment.
        """
        episodes_completed = 0
        pass_idx = 0
        all_scores = []
        all_frames = [] if return_frames else None
        while episodes_completed < num_evaluations:
            obs, infos = self.reset(options=options, seed=self.eval_seeds(pass_idx))
            pass_idx += 1
            if return_frames:
                frame = self.render()
                all_frames.append(frame)
            if hasattr(policy, 'reset'):
                policy.reset()
            episode_steps = 0
            dones = [False] * self.num_envs
            self.scores = np.ones(self.num_envs, dtype=np.float32) * -1000
            while not all(dones) and episode_steps < max_steps:
                if policy is None:
                    actions = self.env.action_space.sample()
                else:
                    actions = policy(obs, infos)
                obs, rewards, terminateds, truncateds, infos= self.step(actions)
                dones = terminateds | truncateds
                # 'eval_score' is thresholded for MIRACLE sim tasks (base_env.py);
                # 'raw_eval_score' is the graduated task score every suite now sets
                # (an alias of 'eval_score' where the suite never thresholded to
                # begin with -- gym, d4rl, real_world), so benchmark aggregation
                # never sees a task's partial-credit scorer collapsed to binary.
                self.update_score(infos['raw_eval_score'])
                episode_steps += 1
                if return_frames:
                    frame = self.render()
                    all_frames.append(frame)
            # one additional step to handle the next step mode of Vectorized environments
            self.step(actions)
            episodes_completed += self.num_envs
            all_scores.append(self.scores)
        all_scores = np.concatenate(all_scores)
        if return_frames:
            return all_scores, all_frames
        return all_scores
    
    def evaluate(self, policy, num_episodes: int = 10, variants=['default']) -> float:
        """Evaluate policy performance."""
        scores = self.rollout(policy, num_episodes)
        results =  {self.robots[0]: {self.tasks[0]: {variants[0]: np.mean(scores)}}}
        return results
    
    def record_videos(self, policy, num_episodes: int = 1, save_dir: str = "videos", label: str = "video", variants=['Demo']):
        """Record videos of policy performance."""
        os.makedirs(save_dir, exist_ok=True)
        video_paths = []
        for i in range(num_episodes):
            _, frames = self.rollout(policy, num_evaluations=1, return_frames=True)
            if frames:
                filename = os.path.join(save_dir, f"{label}_{i}.mp4")
                imageio.mimsave(filename, frames, fps=15)
                video_paths.append(filename)
        return video_paths