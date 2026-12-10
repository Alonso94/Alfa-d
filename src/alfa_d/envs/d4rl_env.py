import warnings
warnings.filterwarnings("ignore", message="Installed mujoco version .* does not meet the requirement", category=UserWarning)

import minari
import gymnasium as gym
import numpy as np
from .base import BaseEnvironment
from .maze_reward import MazeRewardCalculator
from .utils import DatasetFromList

# Define D4RL environment configurations.
#
# NOTE on naming: "pointmaze-full" and "pointmaze-partial" are the same maze and the
# same dataset -- they differ ONLY in observation_key, i.e. full vs PARTIAL
# OBSERVABILITY, not dataset coverage:
#   full    -> "observation"   : position + velocity
#   partial -> "achieved_goal" : position only
# "full" is therefore not the easier variant for imitation-from-observation. Matching a
# position-only occupancy is low-dimensional and task-aligned, whereas position+velocity
# forces the discriminator to also match velocity statistics that are high-variance and
# largely irrelevant to reaching a goal -- it can separate agent from expert on velocity
# alone, and the resulting reward pushes the policy to imitate expert velocities rather
# than reach the goal. Do not read full-vs-partial gaps as a difficulty ordering.
D4RL_ENVIRONMENTS = {
    "pointmaze-full": {
        "dataset": "D4RL/pointmaze/umaze-v2",
        "id": "PointMaze_UMaze-v3",
        "entry_point": "gymnasium_robotics.envs.maze.point_maze:PointMazeEnv",
        "observation_key": "observation",
        "conditioning": "desired_goal",
        "dataset_scale": 1.0,
    },
    "pointmaze-partial": {
        "dataset": "D4RL/pointmaze/umaze-v2",
        "id": "PointMaze_UMaze-v3",
        "entry_point": "gymnasium_robotics.envs.maze.point_maze:PointMazeEnv",
        "observation_key": "achieved_goal",
        "conditioning": "desired_goal",
        "dataset_scale": 1.0,
    },
    "antmaze-transfer": {
        "dataset": "D4RL/pointmaze/umaze-v2",
        "id": "AntMaze_UMaze-v4",
        "entry_point": "gymnasium_robotics.envs.maze.ant_maze_v5:AntMazeEnv",
        "observation_key": "achieved_goal",
        "conditioning": "desired_goal",
        "dataset_scale": 4.0,
    },
}

class D4RLVectorWrapper(gym.vector.VectorObservationWrapper):
    def observations(self, obs):
        """Standardize vectorized observation format."""
        if obs['qpos'].ndim > 2:
            obs['qpos'] = np.array(obs['qpos'][:,-1])
            # obs['qvel'] = np.array(obs['qvel'][:, -1])
        return obs 

class D4RLWrapper(gym.Wrapper):
    """Individual D4RL environment wrapper."""
    def __init__(self, env: gym.Env, observation_key: str = None, conditioning: str = None):
        super().__init__(env)
        self.env = env
        self.episode_steps = 0
        self.observation_key = observation_key
        self.conditioning = conditioning
        # add task embedding and robot embedding to the observation space
        if self.conditioning:
            self.task_emb_dim = self.env.observation_space[self.conditioning].shape[-1]
        else:
            self.task_emb_dim = 2
        self.robot_emb_dim = 2
        self.robot_emb = np.zeros(self.robot_emb_dim)
        self.observation_space = gym.spaces.Dict({
            'observation': self.env.observation_space[self.observation_key],
            'task_embedding': gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.task_emb_dim,), dtype=np.float32),
            'robot_embedding': gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.robot_emb_dim,), dtype=np.float32),
            'qpos': self.env.observation_space['observation'],
            # 'qvel': self.env.observation_space['observation'],
        })
        if hasattr(self.env, '_max_episode_steps'):
            self.max_episode_steps = self.env._max_episode_steps
        else:
            self.max_episode_steps = 200
        # Replace the native exp(-d) dense reward with PBRS shaping for stronger
        # gradient signal (theory-preserving). Only active when reward_type='dense'.
        self.reward_calculator = (
            MazeRewardCalculator()
            if getattr(env.unwrapped, 'reward_type', None) == 'dense'
            else None
        )
    
    def reset(self, **kwargs):
        self.episode_steps = 0
        self.eval_score = 0.0
        ret_dict, info = self.env.reset(**kwargs)
        obs = ret_dict[self.observation_key]
        if self.conditioning:
            task_emb = ret_dict[self.conditioning][-1]
        else:
            task_emb = np.zeros(self.task_emb_dim, dtype=np.float32)
        if self.reward_calculator is not None:
            self.reward_calculator.reset(
                ret_dict['achieved_goal'][-1],
                ret_dict['desired_goal'][-1],
                bool(info.get('success', False)),
            )
        obs = {
            'observation': obs,
            'task_embedding': task_emb,
            'robot_embedding': self.robot_emb,
            'qpos': ret_dict['observation'],
            # 'qvel': ret_dict['observation'],
        }
        info = {
            'robot_action_dim': self.action_space.shape[0],
            'eval_score': self.eval_score,
            'raw_eval_score': self.eval_score,
        }
        return obs, info
    
    def step(self, action):
        self.episode_steps += 1
        action = np.clip(action, self.env.action_space.low, self.env.action_space.high)
        ret_dict, reward, terminated, truncated, info = self.env.step(action)
        obs = ret_dict[self.observation_key]
        truncated = truncated or self.episode_steps >= self.max_episode_steps
        terminated = terminated or info['success']
        self.eval_score = max(self.eval_score, float(info['success']))
        if self.reward_calculator is not None:
            reward, reward_info = self.reward_calculator.step(
                ret_dict['achieved_goal'][-1],
                ret_dict['desired_goal'][-1],
                bool(info['success']),
            )
            info.update(reward_info)
        if self.conditioning:
            task_emb = ret_dict[self.conditioning][-1]
        else:
            task_emb = np.zeros(self.task_emb_dim, dtype=np.float32)
        obs = {
            'observation': obs,
            'task_embedding': task_emb,
            'robot_embedding': self.robot_emb,
            'qpos': ret_dict['observation'],
            # 'qvel': ret_dict['observation'],
        }
        # Standardize info
        info.update({
            'robot_action_dim': self.action_space.shape[0],
            'eval_score': self.eval_score,
            'raw_eval_score': self.eval_score,
        })
        return obs, reward, terminated, truncated, info
    
class D4RLEnvironment(BaseEnvironment):
    """ D4RL environment wrapper inheriting from BaseEnvironment."""
    def __init__(self, env_name: str, num_envs: int = 10, frame_stack: int = 4,
                 dense_reward: bool = False):
        self.env_name = env_name
        self.tasks = [env_name]
        self.robots = ['dummy_robot']
        self.dense_reward = bool(dense_reward)
        self.env_config = D4RL_ENVIRONMENTS[env_name]
        self.conditioning = self.env_config.get('conditioning', None)
        self.observation_key = self.env_config.get('observation_key', 'observation')
        dataset_id = self.env_config.get('dataset', None)
        self.minari_dataset = minari.load_dataset(dataset_id, download=True)
        super().__init__(num_envs, frame_stack)

    def _get_env_spec(self):
        """Get environment specification."""
        # Recover the environment from the dataset
        env = self.minari_dataset.recover_environment(render_mode='rgb_array')
        env.spec.id = D4RL_ENVIRONMENTS[self.env_name]['id']
        env.spec.entry_point = D4RL_ENVIRONMENTS[self.env_name]['entry_point']
        # Minari datasets recover a sparse-reward env; opt into the maze env's
        # dense reward when requested (used for PPO feasibility calibration).
        if self.dense_reward:
            kwargs = dict(env.spec.kwargs or {})
            kwargs['reward_type'] = 'dense'
            env.spec.kwargs = kwargs
        return env.spec
    
    def _get_env_wrappers(self):
        """Create environment wrapper."""
        # pass a partial function to the wrapper adding the conditioning if it exists
        D4RLWrapperWithConditioning = lambda env: D4RLWrapper(env, self.observation_key, self.conditioning)
        return [D4RLWrapperWithConditioning]
    
    def _get_vec_wrappers(self):
        """Create vectorized environment wrapper."""
        return [D4RLVectorWrapper]
    
    def create_dataset(self, num_episodes: int=60, num_transitions: int = 4):
        # Sample episodes for training
        episodes = self.minari_dataset.sample_episodes(num_episodes)
        # Extract trajectories
        observations = [episode.observations[self.observation_key] for episode in episodes]
        observations = [np.array(obs, dtype=np.float32) for obs in observations]
        observations = [obs * self.env_config['dataset_scale'] for obs in observations]
        if self.conditioning:
            task_emb = [episode.observations[self.conditioning][-1] for episode in episodes]
            task_emb = [np.array(te, dtype=np.float32) for te in task_emb]
            task_emb = [te * self.env_config['dataset_scale'] for te in task_emb]
        else:
            task_emb = [np.zeros(8, dtype=np.float32) for _ in episodes]
        self.dataset = DatasetFromList(observations, task_emb, num_transitions)
        return self.dataset