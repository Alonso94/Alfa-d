import torch
import torch.nn as nn
from .base import BaseEncoder

class IdentityEncoder(BaseEncoder):
    def __init__(self, obs_dim, task_emb_dim, robot_emb_dim, qpos_dim, qvel_dim, frame_stack, config):
        super().__init__(obs_dim, task_emb_dim, robot_emb_dim, qpos_dim, qvel_dim, frame_stack, config)
        self.task_conditioning = nn.Linear(obs_dim + task_emb_dim, obs_dim)
        self.robot_conditioning = nn.Linear(obs_dim + robot_emb_dim, obs_dim)
    
    def add_latent_action_dim(self, latent_action_dim):
        self.latent_action_dim = latent_action_dim
        self.latent_action_projection = nn.Linear(self.latent_action_dim, self.obs_dim)

    def forward(self, obs=None, task_emb=None, robot_emb=None, qpos=None, qvel=None, latent_action=None):
        if latent_action is not None:
            state = self.latent_action_projection(latent_action)
        elif obs is not None:
            state = obs
        else:
            raise ValueError("Either obs or latent_action must be provided")
        if task_emb is not None:
            task_emb = task_emb.unsqueeze(1).expand(-1, obs.size(1), -1)  # N x L x D
            state = torch.cat([state, task_emb], dim=-1)
            state = self.task_conditioning(state)
        if robot_emb is not None:
            robot_emb = robot_emb.unsqueeze(1).expand(-1, obs.size(1), -1)  # N x L x D
            state = torch.cat([state, robot_emb], dim=-1)
            state = self.robot_conditioning(state)
        state = state[...,-1, :]  # Return last timestep
        return state