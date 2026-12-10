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

class Discriminator(nn.Module):
    """Discriminator network to distinguish expert vs agent states."""
    def __init__(self, encoder, hidden_dims: List[int], use_spectral_norm: bool = False):
        super().__init__()
        self.encoder = encoder
        self.state_dim = encoder.state_dim
        layers = []
        dims = [self.state_dim] + hidden_dims
        for i in range(len(dims) - 1):
            linear = nn.Linear(dims[i], dims[i+1])
            if use_spectral_norm:
                linear = nn.utils.spectral_norm(linear)
            layers.append(linear)
            layers.append(nn.ReLU())
        # Output layer (single logit)
        out_lin = nn.Linear(dims[-1], 2)
        if use_spectral_norm:
            out_lin = nn.utils.spectral_norm(out_lin)
        layers.append(out_lin)
        self.model = nn.Sequential(*layers)
        self.eval()

    def forward(self, obs: torch.Tensor, task_emb:torch.Tensor) -> torch.Tensor:
        state = self.encoder(obs, task_emb)
        model_output = self.model(state)
        logits, progress = model_output[:, 0], model_output[:, 1]
        progress = F.sigmoid(progress)  # Ensure progress is in [0, 1]
        return logits, progress

class ValueNetwork(nn.Module):
    """Value function network for state value estimation."""
    def __init__(self, encoder, hidden_dims: List[int], activation: str = "relu"):
        super().__init__()
        self.encoder = encoder
        self.state_dim = encoder.state_dim
        self.v_net = build_mlp(self.state_dim, 1, hidden_dims, activation)

    def forward(self, obs, task_emb) -> torch.Tensor:
        state = self.encoder(obs, task_emb)
        return self.v_net(state)
    
class PolicyNetwork(nn.Module):
    """Gaussian policy network for continuous actions."""
    def __init__(self, encoder: nn.Module, action_dim: int, hidden_dims: List[int], activation: str = "relu",
                 init_log_std: float = -0.5, beta: float = 0.5):
        super().__init__()
        # Mean and std networks
        self.encoder = encoder
        self.network = build_mlp(encoder.state_dim, action_dim, hidden_dims, activation)
        self.log_std = nn.Parameter(torch.ones((action_dim)) * init_log_std)
        self.log_std_min = -5.0  # Minimum log std
        self.log_std_max = 2.0    # Maximum log std
        self.beta = beta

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

    def forward(self, obs: torch.Tensor, task_emb: torch.Tensor = None, robot_emb: torch.Tensor = None,
                    qpos: torch.Tensor = None, qvel: torch.Tensor = None,
                action: torch.Tensor = None, robot_action_dim: torch.Tensor = None, discrete: bool = False,
                return_info: bool = False, deterministic: bool = False) -> torch.Tensor:
        state = self.encoder(obs, task_emb, robot_emb, qpos=qpos, qvel=qvel)
        network_output  = self.network(state)
        discrete = False
        if discrete:
            logits = network_output * self.beta  # [B, A]
            if robot_action_dim is not None:
                # mask invalid actions per sample
                idx = torch.arange(logits.size(1), device=logits.device)  # [A]
                mask = idx.unsqueeze(0) < 18   # [B, A]
                very_neg = torch.finfo(logits.dtype).min                  # big negative
                logits = torch.where(mask, logits, torch.full_like(logits, very_neg))
            categorical = torch.distributions.Categorical(logits=logits)
            if action is None:
                action = (torch.argmax(logits, dim=-1) if deterministic
                          else categorical.sample()).detach().long()
            if return_info:
                log_prob = categorical.log_prob(action)
                entropy = categorical.entropy()
                return action, {"log_prob": log_prob, "entropy": entropy}
            return action
        mean = network_output
        log_std = torch.clamp(self.log_std, min=self.log_std_min, max=self.log_std_max)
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
            return action, {
                "log_prob": log_prob, "entropy": entropy,
                "mean": mean, "std": std,
            }
        return action
