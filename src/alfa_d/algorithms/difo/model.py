import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
import math
import numpy as np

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

class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding for diffusion timesteps."""
    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        
    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.embed_dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
        emb = timesteps[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb

class ResidualBlock(nn.Module):
    """Residual block with time and condition embedding."""
    def __init__(self, dim: int, time_embed_dim: int, condition_embed_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.time_proj = nn.Linear(time_embed_dim, dim)
        self.condition_proj = nn.Linear(condition_embed_dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.linear2 = nn.Linear(dim, dim)
        self.activation = nn.SiLU()
        
    def forward(self, x: torch.Tensor, time_emb: torch.Tensor, condition_emb: torch.Tensor) -> torch.Tensor:
        residual = x
        # First layer
        x = self.norm1(x)
        x = self.linear1(x)
        x = x + self.time_proj(time_emb) + self.condition_proj(condition_emb)
        x = self.activation(x)
        # Second layer
        x = self.norm2(x)
        x = self.linear2(x)
        x = self.activation(x)
        return x + residual

class DiffusionDiscriminator(nn.Module):
    """DIFO Diffusion-based Discriminator with U-Net architecture."""
    def __init__(self, encoder, hidden_dims: List[int] = [256, 512, 256], 
                 time_embed_dim: int = 128, num_res_blocks: int = 2):
        super().__init__()
        self.encoder = encoder
        self.state_dim = encoder.state_dim
        self.time_embed_dim = time_embed_dim
        # Time embedding
        self.time_embedding = TimeEmbedding(time_embed_dim)
        # Condition embeddings (expert/agent)
        self.condition_embed_dim = 16
        self.expert_embedding = nn.Parameter(torch.randn(1, self.condition_embed_dim))
        self.agent_embedding = nn.Parameter(torch.randn(1, self.condition_embed_dim))
        self.condition_embed_dim += encoder.task_emb_dim
        # Input projection
        self.input_proj = nn.Linear(self.state_dim + encoder.obs_dim, hidden_dims[0])
        # Encoder (downsampling)
        self.encoder_blocks = nn.ModuleList()
        self.encoder_dims = hidden_dims
        for i in range(len(self.encoder_dims)):
            dim = self.encoder_dims[i]
            blocks = nn.ModuleList([
                ResidualBlock(dim, time_embed_dim, self.condition_embed_dim)
                for _ in range(num_res_blocks)
            ])
            self.encoder_blocks.append(blocks)
        # Middle block
        mid_dim = hidden_dims[-1]
        self.mid_blocks = nn.ModuleList([
            ResidualBlock(mid_dim, time_embed_dim, self.condition_embed_dim)
            for _ in range(num_res_blocks)
        ])
        # Decoder (upsampling)
        self.decoder_blocks = nn.ModuleList()
        decoder_dims = list(reversed(hidden_dims[:-1])) + [hidden_dims[0]]
        for i, dim in enumerate(decoder_dims):
            layer_input_dim = hidden_dims[-1-i] if i == 0 else decoder_dims[i-1]
            skip_dim = hidden_dims[-2-i] if i < len(hidden_dims)-1 else hidden_dims[0]
            # Skip connection projection
            self.decoder_blocks.append(nn.ModuleList([
                nn.Linear(layer_input_dim + skip_dim, dim), #if i < len(decoder_dims)-1 else nn.Linear(layer_input_dim, dim),
                nn.ModuleList([
                    ResidualBlock(dim, time_embed_dim, self.condition_embed_dim)
                    for _ in range(num_res_blocks)
                ])
            ]))
        # Output projections for expert and agent
        self.output_proj_expert = nn.Linear(hidden_dims[0], encoder.obs_dim)
        self.output_proj_agent = nn.Linear(hidden_dims[0], encoder.obs_dim)

    def forward(self, obs: torch.Tensor, task_emb: torch.Tensor, timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            obs: Noisy observations [batch_size, E, state_dim]
            timesteps: Diffusion timesteps [batch_size]
        Returns:
            tuple: (expert_noise_pred, agent_noise_pred)
        """
        state = self.encoder(obs, return_factored=True)
        # Time embedding
        time_emb = self.time_embedding(timesteps)
        # Condition embeddings
        expert_cond = self.expert_embedding.expand(state.shape[0], -1)
        expert_cond = torch.cat([expert_cond, task_emb], dim=-1)
        agent_cond = self.agent_embedding.expand(state.shape[0], -1)
        agent_cond = torch.cat([agent_cond, task_emb], dim=-1)
        # Broadcast encoder state ([B,S] or [B,E,S]) across obs's leading dims
        # so it can be concatenated on the last dim with obs ([B,T,D] or [B,T,E,D]).
        while state.dim() < obs.dim():
            state = state.unsqueeze(1)
        state = state.expand(*obs.shape[:-1], state.size(-1))
        model_input = torch.cat([obs, state], dim=-1)
        # Process with expert conditioning
        expert_pred = self._forward_with_condition(model_input, time_emb, expert_cond)
        expert_pred = self.output_proj_expert(expert_pred)
        # Process with agent conditioning
        agent_pred = self._forward_with_condition(model_input, time_emb, agent_cond)
        agent_pred = self.output_proj_agent(agent_pred)
        return expert_pred, agent_pred
    
    def _forward_with_condition(self, x: torch.Tensor, time_emb: torch.Tensor, 
                               condition_emb: torch.Tensor) -> torch.Tensor:
        """Forward pass with specific conditioning."""
        # Input projection
        h = self.input_proj(x)
        # Expand time and condition embeddings
        while time_emb.dim() < h.dim():
            time_emb = time_emb.unsqueeze(1)
            condition_emb = condition_emb.unsqueeze(1)
        # Store skip connections
        skip_connections = []
        # Encoder
        for blocks in self.encoder_blocks:
            skip_connections.append(h)
            for block in blocks:
                h = block(h, time_emb, condition_emb)
        # Middle
        for block in self.mid_blocks:
            h = block(h, time_emb, condition_emb)
        # Decoder
        for i, (proj, blocks) in enumerate(self.decoder_blocks):
            if i < len(skip_connections):
                skip = skip_connections[-(i+1)]
                h = proj(torch.cat([h, skip], dim=-1))
            else:
                h = proj(h)
            for block in blocks:
                h = block(h, time_emb, condition_emb)
        return h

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
                 init_log_std: float = -0.5):
        super().__init__()
        # Mean and std networks
        self.encoder = encoder
        self.network = build_mlp(encoder.state_dim, action_dim, hidden_dims, activation)
        self.log_std = nn.Parameter(torch.ones((action_dim)) * init_log_std)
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

    def forward(self, obs: torch.Tensor, task_emb: torch.Tensor = None, robot_emb: torch.Tensor = None,
                    qpos: torch.Tensor = None, qvel: torch.Tensor = None,
                action: torch.Tensor = None, robot_action_dim: torch.Tensor = None, discrete: bool = False,
                return_info: bool = False, deterministic: bool = False) -> torch.Tensor:
        state = self.encoder(obs, task_emb, robot_emb, qpos=qpos, qvel=qvel)
        mean  = self.network(state)
        log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        normal = torch.distributions.Normal(mean, std)
        # `deterministic` -> policy MEAN at eval; training stays stochastic.
        if action is None:
            action = mean.detach() if deterministic else normal.sample().detach()
        if return_info:
            log_prob = normal.log_prob(action)
            if robot_action_dim is not None:
                mask = torch.arange(action.size(1), device=action.device) < robot_action_dim.unsqueeze(1)
                log_prob = log_prob.masked_fill(~mask, 0)
            log_prob = log_prob.sum(dim=1)
            entropy = self.entropy(robot_action_dim)
            return action, {"log_prob": log_prob, "entropy": entropy}
        return action
