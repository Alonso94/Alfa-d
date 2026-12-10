import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

from .vq import VQEmbeddingEMA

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
        # H(X) = k / 2 * log(2 * pi * e) + sum(log(std))
        term1 = 0.5 * k * np.log(2 * np.pi * np.e)
        term2 = log_std.sum(dim=-1)
        return term1 + term2

    def forward(self, obs: torch.Tensor, task_emb: torch.Tensor = None,
                action: torch.Tensor = None, return_info: bool = False,
                deterministic: bool = False) -> torch.Tensor:
        state = self.encoder(obs, task_emb)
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
    
class ActionDecoder(nn.Module):
    """Action decoder for the inverse model."""
    def __init__(self, encoder: nn.Module, latent_action_dim: int, action_dim: int, hidden_dims: List[int], activation: str = "relu"):
        super().__init__()
        self.encoder = encoder
        self.robot_emb_dim = encoder.robot_emb_dim
        input_dim = latent_action_dim + encoder.robot_emb_dim
        self.network = build_mlp(input_dim, action_dim, hidden_dims, activation)
        self.log_std = nn.Parameter(torch.ones((action_dim)) * 0.0)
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
        # H(X) = k / 2 * log(2 * pi * e) + sum(log(std))
        term1 = 0.5 * k * np.log(2 * np.pi * np.e)
        term2 = log_std.sum(dim=-1)
        return term1 + term2

    def forward(self, latent_action: torch.Tensor, robot_emb: torch.Tensor, action: torch.Tensor = None,
                robot_action_dim: torch.Tensor = None, return_info: bool = False,
                deterministic: bool = False) -> torch.Tensor:
        # Concatenate latent action with robot embedding
        x = torch.cat([latent_action, robot_emb], dim=-1)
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

class InverseModel(nn.Module):
    """Inverse dynamics model: predicts the action given consecutive observations."""
    def __init__(self, encoder: nn.Module, latent_action_dim: int, hidden_dims: List[int], activation: str = "relu",
                 vq_config: dict = None):
        super().__init__()
        # Input is two concatenated state feature vectors
        self.encoder = encoder
        self.network = build_mlp(2 * encoder.state_dim, latent_action_dim, hidden_dims, activation)
        self.vq = VQEmbeddingEMA(vq_config)

    def forward(self, obs: torch.Tensor, next_obs: torch.Tensor) -> torch.Tensor:
        state = self.encoder(obs)
        next_state = self.encoder(next_obs)
        transition = torch.cat([state, next_state], dim=-1)
        latent_action = self.network(transition)
        la_q, vq_loss, perplexity, _ = self.vq(latent_action)
        if not self.training:
            return la_q
        return la_q, vq_loss, perplexity


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, condition_dim: int = None):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.condition_proj = nn.Linear(condition_dim, dim) if condition_dim is not None else None
        self.norm2 = nn.LayerNorm(dim)
        self.linear2 = nn.Linear(dim, dim)
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor, condition: torch.Tensor=None) -> torch.Tensor:
        residual = x
        # First layer
        x = self.norm1(x)
        x = self.linear1(x)
        if condition is not None:
            x = x + self.condition_proj(condition)
        x = self.activation(x)
        # Second layer
        x = self.norm2(x)
        x = self.linear2(x)
        x = self.activation(x)
        return x + residual

class WorldModel(nn.Module):
    """Forward model that predicts next state from current state and latent action."""
    def __init__(self, encoder: nn.Module, latent_action_dim: int, hidden_dims: List[int], num_res_blocks: int = 2):
        super().__init__()
        # Input is two concatenated state feature vectors
        self.encoder = encoder
        input_dim = encoder.state_dim + latent_action_dim
        output_dim = encoder.state_dim
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dims[0])
        # Encoder (downsampling)
        self.encoder_blocks = nn.ModuleList()
        self.encoder_dims = hidden_dims
        for i in range(len(self.encoder_dims)):
            dim = self.encoder_dims[i]
            blocks = nn.ModuleList([
                ResidualBlock(dim)
                for _ in range(num_res_blocks)
            ])
            self.encoder_blocks.append(blocks)
        # Middle block
        mid_dim = hidden_dims[-1]
        self.mid_blocks = nn.ModuleList([
            ResidualBlock(mid_dim, latent_action_dim)
        ])
        # Decoder (upsampling)
        self.decoder_blocks = nn.ModuleList()
        decoder_dims = list(reversed(hidden_dims[:-1])) + [output_dim]
        for i, dim in enumerate(decoder_dims):
            layer_input_dim = hidden_dims[-1-i] if i == 0 else decoder_dims[i-1]
            skip_dim = hidden_dims[-2-i] if i < len(hidden_dims)-1 else hidden_dims[0]
            # Skip connection projection
            self.decoder_blocks.append(nn.ModuleList([
                nn.Linear(layer_input_dim + skip_dim, dim), #if i < len(decoder_dims)-1 else nn.Linear(layer_input_dim, dim),
                nn.ModuleList([
                    ResidualBlock(dim)
                    for _ in range(num_res_blocks)
                ])
            ]))
        # observation updater
        self.update_observation = nn.Linear(encoder.state_dim + encoder.obs_dim, encoder.obs_dim)

    def forward(self, obs: torch.Tensor, latent_action: torch.Tensor) -> torch.Tensor:
        state = self.encoder(obs)
        x = torch.cat([state, latent_action], dim=-1)
        # Input projection
        h = self.input_proj(x)
        # Store skip connections
        skip_connections = []
        # Encoder
        for blocks in self.encoder_blocks:
            skip_connections.append(h)
            for block in blocks:
                h = block(h)
        # Middle
        for block in self.mid_blocks:
            h = block(h, latent_action)
        # Decoder
        for i, (proj, blocks) in enumerate(self.decoder_blocks):
            if i < len(skip_connections):
                skip = skip_connections[-(i+1)]
                h = proj(torch.cat([h, skip], dim=-1))
            else:
                h = proj(h)
            for block in blocks:
                h = block(h)
        # Update observation with the state information
        obs = obs[:, -1]
        if obs.dim() == 3:
            h = h.unsqueeze(1).expand(-1, obs.size(1), -1)
        x = torch.cat([obs, h], dim=-1)
        obs = self.update_observation(x)
        return obs
    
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
