
import numpy as np
import functools
import random

from torch.utils.data import Dataset, DataLoader

import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
from gymnasium.wrappers import FrameStackObservation

def make_vec_env(env_spec, num_envs: int = 1, frame_stack: int = 1, 
                 env_wrappers = [], vec_wrappers = [],
                 **env_kwargs):
    """
    Create a vectorized environment based on the given specification.
    Args:
        env_spec: Environment specification (e.g., environment ID or env.spec)
        num_envs: Number of parallel environments to create
        parallel: Whether to use asynchronous vectorized environments
        env_kwargs: Additional keyword arguments to pass to the environment constructor
    """
    def make_env_fn(seed: int):
        """Create one env, seeding the worker's GLOBAL RNG: MIRACLE's BaseTask.seed()
        draws from np.random, which forks identically, so without this every sub-env
        builds the same layout and an N-env evaluation collapses to n=1."""
        np.random.seed(seed)
        random.seed(seed)
        env = gym.make(env_spec, **env_kwargs)
        env.reset(seed=seed)
        if frame_stack > 1:
            env = FrameStackObservation(env, stack_size=frame_stack)
        for wrapper in env_wrappers:
            env = wrapper(env)
        return env
    # Create a list of environment creation functions
    seeds = np.random.randint(0, 2**31 - 1, size=num_envs).tolist()
    env_fns = [functools.partial(make_env_fn, seed=seed) for seed in seeds]
    # AsyncVectorEnv is 2x faster than SyncVectorEnv in most cases
    vec_env = AsyncVectorEnv(env_fns, shared_memory=False)
    # vec_env = SyncVectorEnv(env_fns)
    for vec_wrapper in vec_wrappers:
        vec_env = vec_wrapper(vec_env)
    return vec_env
    
class DatasetFromList(Dataset):
    def __init__(self, observations, task_emb, num_transitions: int = 4):
        self.sequence_length = num_transitions + 1
        self.observations = observations
        self.task_emb = task_emb
        traj_samples = [0] + [len(traj) for traj in observations]
        self.traj_start_idx = np.cumsum(traj_samples)
    
    def __len__(self):
        return self.traj_start_idx[-1]
    
    def global_to_local_idx(self, idx):
        traj_id = np.searchsorted(self.traj_start_idx[1:], idx, side='right')
        local_idx = idx - self.traj_start_idx[traj_id]
        return traj_id, local_idx
    
    def __getitem__(self, idx):
        traj_id, local_idx = self.global_to_local_idx(idx)
        local_indices = np.maximum(np.arange(local_idx-self.sequence_length, local_idx), 0)
        obs = [self.observations[traj_id][i] for i in local_indices]
        task_emb = self.task_emb[traj_id]
        return np.array(obs, dtype=np.float32), np.array(task_emb, dtype=np.float32)