"""Base classes for observation encoders."""
from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import Dict, Any, List, Tuple, Optional

class BaseEncoder(nn.Module, ABC):
    """Base class for state encoders."""
    def __init__(self, obs_dim, task_emb_dim, robot_emb_dim, qpos_dim, qvel_dim, frame_stack, config: Dict[str, Any]):
        super().__init__()
        self.obs_dim = obs_dim
        self.temporal_feature_dim = 3 * obs_dim  # obs, velocity, acceleration
        self.state_dim = config.get("output_dim", obs_dim)
        self.task_emb_dim = task_emb_dim
        self.robot_emb_dim = robot_emb_dim
        self.qpos_dim = qpos_dim
        self.qvel_dim = qvel_dim
        self.frame_stack = frame_stack
        self.config = config
    
    @abstractmethod
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        pass

    def compute_temporal_features(self, obs, dt=0.01):
        """Compute temporal difference features to help infer velocity from positions.
        Args:
            obs: Tensor of shape (batch, T, obs_dim) or (batch, T, E, obs_dim) for factored state
        Returns:
            Tensor with original obs concatenated with velocity (1st order diff) and 
            acceleration (2nd order diff) estimates.
        """
        velocity = torch.diff(obs, dim=1)
        velocity = torch.cat([velocity[:, :1], velocity], dim=1)
        velocity = velocity / dt
        acceleration = torch.diff(velocity, dim=1)
        acceleration = torch.cat([acceleration[:, :1], acceleration], dim=1)
        obs =  torch.cat([obs, velocity, acceleration], dim=-1)
        return obs[:, -1]  # Return only the last time step