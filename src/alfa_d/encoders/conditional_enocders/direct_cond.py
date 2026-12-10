import torch
import torch.nn as nn
from ..base import BaseEncoder

class ConditioningBlock(nn.Module):
    def __init__(self, cond_dim, hidden_dim):
        super().__init__()
        self.fc = nn.Linear(cond_dim, hidden_dim)
        self.silu = nn.SiLU()

    def forward(self, x, cond):
        cond = self.fc(cond)
        cond = self.silu(cond)
        if cond.dim() == 2 and x.dim() == 3:  # factored state
            cond = cond.unsqueeze(1).repeat(1, x.size(1), 1)
        return x + cond

# Direct Conditioning
class DirectConditioningEncoder(BaseEncoder):
    def __init__(self, obs_dim, task_emb_dim, robot_emb_dim, qpos_dim, qvel_dim, frame_stack, config):
        super().__init__(obs_dim, task_emb_dim, robot_emb_dim, qpos_dim, qvel_dim, frame_stack, config)
        hidden_dim = config["hidden_dim"]
        output_dim = config["output_dim"]
        self.hidden_dim = hidden_dim
        self.state_dim = output_dim
        self.frame_stack = frame_stack
        self.obs_proj = nn.Linear(self.temporal_feature_dim, hidden_dim)
        self.entity_self_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.task_conditioning = ConditioningBlock(task_emb_dim, hidden_dim)
        self.robot_conditioning = ConditioningBlock(robot_emb_dim, hidden_dim)
        # Additional conditioning for qpos and qvel via concatenation and projection
        self.qpos_conditioning = ConditioningBlock(qpos_dim, hidden_dim)
        self.qvel_conditioning = ConditioningBlock(qvel_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def add_latent_action_dim(self, latent_action_dim):
        self.latent_action_dim = latent_action_dim
        self.latent_action_projection = nn.Linear(self.latent_action_dim, self.hidden_dim)

    def forward(self, obs=None, task_emb=None, robot_emb=None, qpos=None, qvel=None, latent_action=None,
                return_factored=False):
        if latent_action is not None:
            state = self.latent_action_projection(latent_action)
        elif obs is not None:
            # Compute temporal features (obs, velocity, acceleration)
            obs = self.compute_temporal_features(obs)
            state = self.obs_proj(obs)
            if state.dim() == 3:  # factored state
                # apply self-attention to share information across entities
                attn_output, _ = self.entity_self_attention(state, state, state, need_weights=False)
                state = self.attn_norm(state + attn_output)
        else:
            raise ValueError("Either obs or latent_action must be provided")
        state_residual = state.clone()
        if task_emb is not None:
            state = self.task_conditioning(state, task_emb)
        if robot_emb is not None:
            state = self.robot_conditioning(state, robot_emb)
        if qpos is not None:
            state = self.qpos_conditioning(state, qpos)
        if qvel is not None:
            state = self.qvel_conditioning(state, qvel)
        state = state_residual + self.output_layer(state)
        if not return_factored:
            state = state.mean(dim=1) if state.dim() == 3 else state  # Aggregate if factored
        return state