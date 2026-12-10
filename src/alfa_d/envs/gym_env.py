import gymnasium as gym
import numpy as np
from typing import Dict, Any, Tuple
from .base import BaseEnvironment
from .utils import DatasetFromList
import os
import pickle
from PIL import Image

# Define Gym environment configurations
GYM_ENVIRONMENTS = {
    "pendulum": {
        "env_id": "Pendulum-v1",
        "max_episode_steps": 200,
        "success_monitor": "reward",
        "success_reward": -1.0,
    },
    "cartpole": {
        "env_id": "CartPole-v0",
        "max_episode_steps": 200,
        "success_monitor": "reward_threshold",
        "success_threshold": 195.0,
    },
    "mountaincar": {
        "env_id": "MountainCar-v0",
        "max_episode_steps": 200,
        "success_monitor": "termination",
    },
    "mountaincar_continuous": {
        "env_id": "MountainCarContinuous-v0",
        "max_episode_steps": 200,
        "success_monitor": "termination",
    },
    "acrobot": {
        "env_id": "Acrobot-v1",
        "max_episode_steps": 500,
        "success_monitor": "reward",
        "success_reward": -1.0,
    },
}

class GymWrapper(gym.Wrapper):
    """Individual Gymnasium environment wrapper."""
    def __init__(self, env: gym.Env, env_config: Dict[str, Any]):
        super().__init__(env)
        self.env = env
        self.env_config = env_config
        self.episode_steps = 0
        self.task_emb_dim = 2
        self.robot_emb_dim = 2
        self.task_emb = np.zeros(self.task_emb_dim, dtype=np.float32)
        self.robot_emb = np.zeros(self.robot_emb_dim, dtype=np.float32)
        self.max_episode_steps = env_config.get("max_episode_steps", 200)
        self.observation_space = gym.spaces.Dict({
            'observation': self.env.observation_space,
            'task_embedding': gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.task_emb_dim,), dtype=np.float32),
            'robot_embedding': gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.robot_emb_dim,), dtype=np.float32),
        })

    def reset(self, **kwargs):
        self.episode_steps = 0
        self.episode_reward = 0.0
        obs, info = self.env.reset(**kwargs)
        obs = {
            'observation': obs,
            'task_embedding': self.task_emb,
            'robot_embedding': self.robot_emb,
        }
        info = {
            'robot_action_dim': self.action_space.n if hasattr(self.action_space, 'n') else self.action_space.shape[0],
            'eval_score': -1000.0,
            'raw_eval_score': -1000.0,
        }
        return obs, info

    def step(self, action):
        self.episode_steps += 1
        if hasattr(self.env.action_space, 'n'):  # Discrete action space
            action = int(np.argmax(action))
        else:  # Continuous action space
            action = np.clip(action, self.env.action_space.low, self.env.action_space.high)
        ret = self.env.step(action)
        if len(ret) == 5:
            obs, reward, terminated, truncated, info = ret
        else:
            obs, reward, terminated, info = ret
            truncated = False
        truncated = truncated or self.episode_steps >= self.max_episode_steps
        eval_score = self._compute_eval_score(reward, terminated)
        obs = {
            'observation': obs,
            'task_embedding': self.task_emb,
            'robot_embedding': self.robot_emb,
        }
        info.update({
            'robot_action_dim': self.action_space.n if hasattr(self.action_space, 'n') else self.action_space.shape[0],
            'eval_score': eval_score,
            'raw_eval_score': eval_score,
        })
        return obs, reward, terminated, truncated, info

    def _compute_eval_score(self, reward, terminated):
        if self.env_config['success_monitor'] == 'reward':
            self.episode_reward += reward
            return self.episode_reward
        elif self.env_config['success_monitor'] == 'termination':
            return terminated
        elif self.env_config['success_monitor'] == 'reward_threshold':
            return reward >= self.env_config["success_threshold"]
        return 0.0

class GymEnvironment(BaseEnvironment):
    """Optimized Gymnasium environment wrapper inheriting from BaseEnvironment."""
    def __init__(self, env_name, num_envs=10, frame_stack=4, use_wandb=False):
        self.env_name_key = env_name
        self.tasks = [env_name]
        self.robots = ['dummy_robot']
        self.use_wandb = use_wandb
        self.env_config = GYM_ENVIRONMENTS[env_name]
        super().__init__(num_envs, frame_stack)
        self.stacked_frames = True

    def _get_env_spec(self):
        """Get environment specification."""
        return gym.spec(self.env_config['env_id'])

    def _get_env_wrappers(self):
        """Create environment wrapper."""
        GymWrapperWithConfig = lambda env: GymWrapper(env, self.env_config)
        return [GymWrapperWithConfig]
    
    def render(self):
        """Render environment."""
        frame = self.env.render()[0]
        image = Image.fromarray(frame)
        frame = np.array(image.resize((128, 128)))
        return frame

    def update_score(self, eval_score):
        self.scores = eval_score
    
    def create_dataset(self, num_episodes: int=40, num_transitions: int = 4):
        os.makedirs('datasets', exist_ok=True)
        dataset_path = f"datasets/{self.env_name}_{num_episodes}.pkl"
        if os.path.exists(dataset_path):
            with open(dataset_path, 'rb') as f:
                data = pickle.load(f)
            self.observations = data['observations']
            self.task_embs = data['task_embs']
        else:
            from alfa_d.agents.gym_agent import GymAgent
            from alfa_d.algorithms import SAC, PPO
            agent = GymAgent(env_name=self.env_name_key, seed=0, use_wandb=self.use_wandb, data_collector=True)
            algorithm = SAC(agent)
            algorithm.run()
            print('Collecting expert data')
            agent.interact(num_episodes=num_episodes)
            # get average reward
            rewards = agent.online_buffer.data['rewards']
            rewards = [np.sum(r.numpy()) for r in rewards]
            print(f'Average reward over {num_episodes} episodes: {np.mean(rewards)}')
            print('Saving dataset')
            self.observations = agent.online_buffer.data['observation']
            self.task_embs = agent.online_buffer.data['task_embedding']
            # Save dataset to file
            with open(dataset_path, 'wb') as f:
                pickle.dump({
                    'observations': self.observations,
                    'task_embs': self.task_embs,
                }, f)
            agent.close()
        self.dataset = DatasetFromList(self.observations, self.task_embs, num_transitions)
        return self.dataset