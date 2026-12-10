import torch
import torch.nn as nn
import numpy as np
from typing import List

def build_mlp(input_dim: int, output_dim: int, hidden_dims: List[int], activation: str = "relu") -> nn.Sequential:
    layers = []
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

class QNetwork(nn.Module):
    """Q-network for state-action value estimation."""
    def __init__(self, encoder, action_dim: int, hidden_dims: List[int], activation: str = "relu"):
        super().__init__()
        self.encoder = encoder
        input_dim = encoder.state_dim + action_dim
        self.q_net = build_mlp(input_dim, 1, hidden_dims, activation)

    def forward(self, obs: torch.Tensor, action: torch.Tensor, task_emb: torch.Tensor, robot_emb: torch.Tensor) -> torch.Tensor:
        state = self.encoder(obs, task_emb, robot_emb)
        input_tensor = torch.cat([state, action], dim=-1)
        return self.q_net(input_tensor).squeeze(-1)
    
class PolicyNetwork(nn.Module):
    """Gaussian policy network for continuous actions."""
    def __init__(self, encoder: nn.Module, action_dim: int, hidden_dims: List[int], activation: str = "relu",
                 action_scale: float = 1.0, action_bias: float = 0.0,
                 param_std: bool = True
                 ):
        super().__init__()
        self.encoder = encoder
        self.action_scale = action_scale
        self.action_bias = action_bias
        self.log_action_scale = float(np.log(self.action_scale))
        self.eps = 1e-6
        self.trunk = build_mlp(encoder.state_dim, hidden_dims[-1], hidden_dims[:-1], activation)
        # Separate heads for mean and log_std
        self.mean_head = nn.Linear(hidden_dims[-1], action_dim)
        self.param_std = param_std
        self.log_std_head = nn.Linear(hidden_dims[-1], action_dim)
        self.log_std = nn.Parameter(torch.ones((action_dim)) * -0.5)
        self.log_std_min = -20.0
        self.log_std_max = 2.0
    
    def entropy(self, log_std, robot_action_dim) -> torch.Tensor:
        if robot_action_dim is not None:
            k = robot_action_dim
            mask = torch.arange(log_std.size(1), device=log_std.device) < k.unsqueeze(1)
            log_std = log_std.masked_fill(~mask, 0)
        else:
            k = log_std.size(0)
        # closed form entropy for Gaussian distribution
        # H(X) = k / 2 * log(sqrt(2 * pi * e)) + sum(log(std^2))
        term1 = 0.5 * k * np.log(2 * np.pi * np.e)
        term2 = log_std.sum(dim=-1)
        return (term1 + term2) / k  # Normalize by action dimension
    
    def forward(self, obs: torch.Tensor, task_emb: torch.Tensor = None, robot_emb: torch.Tensor = None,
                qpos: torch.Tensor = None, qvel: torch.Tensor = None,
                action: torch.Tensor = None, robot_action_dim: torch.Tensor = None, return_info: bool = False,
                deterministic: bool = False) -> torch.Tensor:
        state = self.encoder(obs, task_emb, robot_emb, qpos=qpos, qvel=qvel)
        trunk_output = self.trunk(state)
        mean = self.mean_head(trunk_output)
        if self.param_std:
            log_std = self.log_std.unsqueeze(0).expand_as(mean)
        else:
            log_std= self.log_std_head(trunk_output)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        # Create normal distribution
        normal = torch.distributions.Normal(mean, std)
        if action is None:
            # Sample action using reparameterization trick
            # `deterministic` uses the MEAN, still squashed+scaled below (else out of bounds).
            raw_action = mean.detach() if deterministic else normal.rsample()
            action = torch.tanh(raw_action)
            action = action * self.action_scale + self.action_bias
        else:
            # If action is provided, it's already tanh-squashed, so invert it
            safe_action = (action - self.action_bias) / self.action_scale
            safe_action = torch.clamp(safe_action, -0.999, 0.999)
            raw_action = torch.atanh(safe_action)
        if return_info:
            log_prob = normal.log_prob(raw_action)
            # Tanh correction: use clamped action to avoid log(0)
            safe_action = (action - self.action_bias) / self.action_scale
            safe_action = torch.clamp(safe_action, -0.999, 0.999)
            tanh_correction = torch.log(1 - safe_action.pow(2) + self.eps) + self.log_action_scale
            # Handle robot action dimension masking
            if robot_action_dim is not None:
                mask = torch.arange(action.size(1), device=action.device) < robot_action_dim.unsqueeze(1)
                log_prob = log_prob.masked_fill(~mask, 0)
                tanh_correction = tanh_correction.masked_fill(~mask, 0)
                action = action.masked_fill(~mask, 0)
            log_prob = log_prob.sum(dim=1) - tanh_correction.sum(dim=1)
            entropy = self.entropy(log_std, robot_action_dim)
            return action, {"log_prob": log_prob.squeeze(-1), "entropy": entropy}
        return action
    
class InverseModel(nn.Module):
    """Inverse dynamics model: predicts the action given consecutive observations."""
    def __init__(self, encoder: nn.Module, action_dim: int, hidden_dims: List[int], activation: str = "relu",
                 action_scale: float = 1.0, action_bias: float = 0.0,
                 param_std: bool = True):
        super().__init__()
        # Input is two concatenated state feature vectors
        self.encoder = encoder
        self.action_scale = action_scale
        self.action_bias = action_bias
        self.log_action_scale = float(np.log(self.action_scale))
        self.eps = 1e-6
        input_size = 2 * encoder.state_dim + encoder.robot_emb_dim
        self.trunk = build_mlp(input_size, hidden_dims[-1], hidden_dims[:-1], activation)
        self.mean_head = nn.Linear(hidden_dims[-1], action_dim)
        self.param_std = param_std
        self.log_std = nn.Parameter(torch.ones((action_dim)) * -0.5)
        self.log_std_head = nn.Linear(hidden_dims[-1], action_dim)
        self.log_std_min = -20.0  # Minimum log std
        self.log_std_max = 2.0    # Maximum log std

    def entropy(self, log_std, robot_action_dim) -> torch.Tensor:
        if robot_action_dim is not None:
            k = robot_action_dim
            mask = torch.arange(log_std.size(1), device=log_std.device) < k.unsqueeze(1)
            log_std = log_std.masked_fill(~mask, 0)
        else:
            k = log_std.size(0)
        # closed form entropy for Gaussian distribution
        # H(X) = k / 2 * log(sqrt(2 * pi * e)) + sum(log(std^2))
        term1 = 0.5 * k * np.log(2 * np.pi * np.e)
        term2 = log_std.sum(dim=-1)
        return (term1 + term2) / k  # Normalize by action dimension

    def forward(self, obs: torch.Tensor, next_obs: torch.Tensor, robot_emb: torch.Tensor, 
                action: torch.Tensor = None, robot_action_dim: torch.Tensor = None, return_info: bool = False) -> torch.Tensor:
        state = self.encoder(obs)
        next_state = self.encoder(next_obs)
        transition = torch.cat([state, next_state, robot_emb], dim=-1)
        trunk_output = self.trunk(transition)
        mean = self.mean_head(trunk_output)
        if self.param_std:
            log_std = self.log_std.unsqueeze(0).expand_as(mean)
        else:
            log_std= self.log_std_head(trunk_output)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        # Create normal distribution
        normal = torch.distributions.Normal(mean, std)
        if action is None:
            # Sample action using reparameterization trick
            raw_action = normal.rsample()
            action = torch.tanh(raw_action)
            action = action * self.action_scale + self.action_bias
        else:
            # If action is provided, it's already tanh-squashed, so invert it
            safe_action = (action - self.action_bias) / self.action_scale
            safe_action = torch.clamp(safe_action, -0.999, 0.999)
            raw_action = torch.atanh(safe_action)
        if return_info:
            log_prob = normal.log_prob(raw_action)
            # Tanh correction: must be done BEFORE masking
            safe_action = (action - self.action_bias) / self.action_scale
            safe_action = torch.clamp(safe_action, -0.999, 0.999)
            tanh_correction = torch.log(1 - safe_action.pow(2) + self.eps) + self.log_action_scale
            # Handle robot action dimension masking
            if robot_action_dim is not None:
                mask = torch.arange(action.size(1), device=action.device) < robot_action_dim.unsqueeze(1)
                log_prob = log_prob.masked_fill(~mask, 0)
                tanh_correction = tanh_correction.masked_fill(~mask, 0)
                action = action.masked_fill(~mask, 0)
            log_prob = log_prob.sum(dim=1) - tanh_correction.sum(dim=1)
            entropy = self.entropy(log_std, robot_action_dim)
            return action, {"log_prob": log_prob.squeeze(-1), "entropy": entropy}
        return action
