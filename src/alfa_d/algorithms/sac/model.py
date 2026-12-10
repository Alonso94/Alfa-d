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
    """Q-network for state-action value estimation in SAC."""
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
    """Gaussian policy network for continuous actions with tanh squashing."""
    def __init__(self, encoder: nn.Module, action_dim: int, hidden_dims: List[int], activation: str = "relu"):
        super().__init__()
        self.encoder = encoder
        self.action_dim = action_dim
        # Shared trunk
        self.trunk = build_mlp(encoder.state_dim, hidden_dims[-1], hidden_dims[:-1], activation)
        # Separate heads for mean and log_std
        self.mean_head = nn.Linear(hidden_dims[-1], action_dim)
        self.log_std_head = nn.Linear(hidden_dims[-1], action_dim)
        # Action bounds
        self.log_std_min = -20.0
        self.log_std_max = 2
        self.eps = 1e-6

    def entropy(self, log_std, robot_action_dim) -> torch.Tensor:
        if robot_action_dim is not None:
            k = robot_action_dim
        else:
            k = log_std.size(0)
        # closed form entropy for Gaussian distribution
        # H(X) = k / 2 * log(sqrt(2 * pi * e)) + sum(log(std^2))
        term1 = 0.5 * k * np.log(2 * np.pi * np.e)
        term2 = log_std.sum(dim=-1)
        return (term1 + term2) / k  # Normalize by action dimension
    
    def forward(self, obs: torch.Tensor, task_emb: torch.Tensor = None, robot_emb: torch.Tensor = None,
                action: torch.Tensor = None, robot_action_dim: torch.Tensor = None, return_info: bool = False,
                deterministic: bool = False) -> torch.Tensor:
        state = self.encoder(obs, task_emb, robot_emb)
        trunk_output = self.trunk(state)
        mean = self.mean_head(trunk_output)
        log_std= self.log_std_head(trunk_output)
        # if self.training:
        #     log_std.register_hook(lambda grad: print("Log std grad norm:", grad.norm().item()))
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        # log_std_range = self.log_std_max - self.log_std_min
        # log_std = self.log_std_min + 0.5 * (torch.tanh(0.5 * log_std_raw) + 1.0) * log_std_range
        std = torch.exp(log_std)
        # Create normal distribution
        normal = torch.distributions.Normal(mean, std)
        # `deterministic` -> policy MEAN at eval; training stays stochastic.
        # NOTE: no tanh/action_scale here despite the docstring -- pre-existing, left as is.
        if action is None:
            # Sample action using reparameterization trick
            action = mean.detach() if deterministic else normal.rsample()
        if return_info:
            log_prob = normal.log_prob(action)
            # Handle robot action dimension masking
            if robot_action_dim is not None:
                mask = torch.arange(action.size(1), device=action.device) < robot_action_dim.unsqueeze(1)
                log_prob = log_prob.masked_fill(~mask, 0)
                action = action.masked_fill(~mask, 0)
            log_prob = log_prob.sum(dim=1,)
            entropy = self.entropy(log_std, robot_action_dim)
            return action, {"log_prob": log_prob.squeeze(-1), "entropy": entropy}
        return action

class ValueNetwork(nn.Module):
    """Value function network for state value estimation."""
    def __init__(self, encoder, hidden_dims: List[int], activation: str = "relu"):
        super().__init__()
        self.encoder = encoder
        self.state_dim = encoder.state_dim
        self.v_net = build_mlp(self.state_dim, 1, hidden_dims, activation)

    def forward(self, obs, task_emb, robot_emb) -> torch.Tensor:
        state = self.encoder(obs, task_emb, robot_emb)
        return self.v_net(state)
