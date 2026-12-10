import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

import numpy as np

def build_mlp(input_dim: int, output_dim: int, hidden_dims: List[int], activation: str = "relu") -> nn.Sequential:
    layers = []
    # Activation function selection
    if activation == "relu":
        act_fn = nn.ReLU
    elif activation == "tanh":
        act_fn = nn.Tanh
    elif activation == "leaky_relu":
        act_fn = lambda: nn.LeakyReLU(0.2)
    else:
        act_fn = nn.ReLU
    dims = [input_dim] + hidden_dims
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i+1]))
        layers.append(act_fn())
    layers.append(nn.Linear(dims[-1], output_dim))
    return nn.Sequential(*layers)

class PolicyNetwork(nn.Module):
    """Gaussian policy network for continuous actions."""
    def __init__(self, encoder: nn.Module, latent_action_dim: int, hidden_dims: List[int], activation: str = "relu"):
        super().__init__()
        # Mean and std networks
        self.encoder = encoder
        self.network = build_mlp(encoder.state_dim, latent_action_dim, hidden_dims, activation)
        self.log_std = nn.Parameter(torch.ones((latent_action_dim)) * 0.5)
        self.log_std_min = -5.0  # Minimum log std
        self.log_std_max = 2.0    # Maximum log std
    
    def entropy(self, robot_action_dim=None) -> torch.Tensor:
        log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max)
        if robot_action_dim is not None:
            k = robot_action_dim
            mask = torch.arange(log_std.size(0), device=log_std.device) < k.unsqueeze(1)
            log_std = log_std.masked_fill(~mask, 0)
        else:
            k = self.log_std.size(0)
        # closed form entropy for Gaussian distribution
        # H(X) = k / 2 * log(sqrt(2 * pi * e)) + sum(log(std^2))
        term1 = 0.5 * k * np.log(2 * np.pi * np.e)
        term2 = log_std.sum(dim=-1)
        return (term1 + term2) / k  # Normalize by action dimension

    def forward(self, obs: torch.Tensor, task_emb: torch.Tensor = None,
                action: torch.Tensor = None, return_info: bool = False,
                deterministic: bool = False) -> torch.Tensor:
        state = self.encoder(obs=obs, task_emb=task_emb)
        mean  = self.network(state)
        log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        normal = torch.distributions.Normal(mean, std)
        if action is None:
            action = mean.detach() if deterministic else normal.sample().detach()
        if return_info:
            log_prob = normal.log_prob(action)
            log_prob = log_prob.sum(dim=1)
            entropy = self.entropy()
            return action, {"log_prob": log_prob, "entropy": entropy, "mean": mean, "std": std}
        return action

class InverseModel(nn.Module):
    """Inverse dynamics model: predicts the action given consecutive observations."""
    def __init__(self, encoder: nn.Module, latent_action_dim: int, hidden_dims: List[int], activation: str = "relu"):
        super().__init__()
        # Input is two concatenated state feature vectors
        self.encoder = encoder
        self.network = build_mlp(2 * encoder.state_dim, latent_action_dim, hidden_dims, activation)

    def forward(self, obs: torch.Tensor, next_obs: torch.Tensor) -> torch.Tensor:
        state = self.encoder(obs=obs)
        next_state = self.encoder(obs=next_obs)
        transition = torch.cat([state, next_state], dim=-1)
        latent_action = self.network(transition)
        return latent_action

class ActionDecoder(nn.Module):
    """Action decoder for the inverse model."""
    def __init__(self, encoder: nn.Module, latent_action_dim: int, action_dim: int, hidden_dims: List[int], activation: str = "relu"):
        super().__init__()
        self.encoder = encoder
        self.encoder.add_latent_action_dim(latent_action_dim)
        self.network = build_mlp(encoder.state_dim, action_dim, hidden_dims, activation)
        self.log_std = nn.Parameter(torch.ones((action_dim)) * 0.5)
        self.log_std_min = -5.0  # Minimum log std
        self.log_std_max = 2.0    # Maximum log std
    
    def entropy(self, robot_action_dim=None) -> torch.Tensor:
        log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max)
        if robot_action_dim is not None:
            k = robot_action_dim
            mask = torch.arange(log_std.size(0), device=log_std.device) < k.unsqueeze(1)
            log_std = log_std.masked_fill(~mask, 0)
        else:
            k = self.log_std.size(0)
        # closed form entropy for Gaussian distribution
        # H(X) = k / 2 * log(sqrt(2 * pi * e)) + sum(log(std^2))
        term1 = 0.5 * k * np.log(2 * np.pi * np.e)
        term2 = log_std.sum(dim=-1)
        return (term1 + term2) / k  # Normalize by action dimension

    def forward(self, latent_action: torch.Tensor, robot_emb: torch.Tensor, 
                qpos: torch.Tensor = None, qvel: torch.Tensor = None,
                action: torch.Tensor = None, robot_action_dim: torch.Tensor = None,
                return_info: bool = False, deterministic: bool = False) -> torch.Tensor:
        # use the encoder to condition latent action
        x = self.encoder(latent_action=latent_action, robot_emb=robot_emb, qpos=qpos, qvel=qvel)
        mean = self.network(x)
        log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        normal = torch.distributions.Normal(mean, std)
        if action is None:
            action = mean.detach() if deterministic else normal.sample().detach()
        if return_info:
            log_prob = normal.log_prob(action)
            if robot_action_dim is not None:
                mask = torch.arange(action.size(1), device=action.device) < robot_action_dim.unsqueeze(1)
                log_prob = log_prob.masked_fill(~mask, 0)
            log_prob = log_prob.sum(dim=1)
            entropy = self.entropy(robot_action_dim)
            return action, {"log_prob": log_prob, "entropy": entropy, "mean": mean, "std": std}
        return action
