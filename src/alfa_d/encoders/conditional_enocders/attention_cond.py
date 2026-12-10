import torch
import torch.nn as nn
from ..base import BaseEncoder


class AttentionBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1, use_ffn=True):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads,
                                                    batch_first=True, dropout=dropout)
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.pre_norm = nn.LayerNorm(hidden_dim)
        self.use_ffn = use_ffn
        if use_ffn:
            self.ffn_norm = nn.LayerNorm(hidden_dim)
            self.ffn = nn.Sequential(
                nn.Linear(hidden_dim, 4 * hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(4 * hidden_dim, hidden_dim),
            )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, context):
        q = self.query_norm(query)
        ctx = self.pre_norm(context)
        attn_output, _ = self.self_attention(q, ctx, ctx, need_weights=False)
        x = query + self.dropout(attn_output)
        if self.use_ffn:
            x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return x


class AttentionConditioningEncoder(BaseEncoder):
    def __init__(self, obs_dim, task_emb_dim, robot_emb_dim, qpos_dim, qvel_dim, frame_stack, config):
        super().__init__(obs_dim, task_emb_dim, robot_emb_dim, qpos_dim, qvel_dim, frame_stack, config)
        hidden_dim = config["hidden_dim"]
        output_dim = config["output_dim"]
        num_blocks = config["num_blocks"]
        dropout = config.get("dropout", 0.1)
        use_ffn = config.get("use_ffn", True)
        # Readout over the (permutation-invariant) entity tokens:
        #   "cls"  - a learned CLS query: task-discriminative, selective; best for
        #            discriminator / occupancy methods (GAIFO, DIFO, SMODICE, ...).
        #   "sum"  - additive pool: state-preserving (delta is linear in the tokens),
        #            best for inverse-dynamics methods (LABCO, BCO, LAPO).
        #   "mean" - normalized additive pool.
        # Backward compatible with the legacy boolean `use_cls_pool`.
        self.aggregation = config.get("aggregation", "cls" if config.get("use_cls_pool", True) else "mean")
        assert self.aggregation in ("cls", "mean", "sum"), f"unknown aggregation: {self.aggregation}"
        self.use_cls_pool = self.aggregation == "cls"
        self.use_skip = config.get("use_skip", True)
        # Opt-in learned positional code across entity tokens. Default off keeps the
        # encoder permutation-invariant; enabling it makes the encoder order-sensitive
        # (used only for the FixColour permutation-diagnostic encoder ablation).
        self.entity_positional_encoding = config.get("entity_positional_encoding", False)
        if self.entity_positional_encoding:
            self.entity_pos = nn.Parameter(torch.zeros(1, config.get("max_entities", 16), hidden_dim))
            nn.init.normal_(self.entity_pos, std=0.02)
        self.hidden_dim = hidden_dim
        self.state_dim = output_dim
        self.frame_stack = frame_stack
        self.obs_proj = nn.Linear(self.temporal_feature_dim, hidden_dim)
        self.entity_self_attention_blocks = nn.ModuleList(
            [AttentionBlock(hidden_dim, dropout=dropout, use_ffn=use_ffn) for _ in range(num_blocks)]
        )
        self.task_emb_proj = nn.Linear(task_emb_dim, hidden_dim) if task_emb_dim > 0 else None
        self.robot_emb_proj = nn.Linear(robot_emb_dim, hidden_dim) if robot_emb_dim > 0 else None
        self.qpos_proj = nn.Linear(qpos_dim, hidden_dim) if qpos_dim > 0 else None
        self.qvel_proj = nn.Linear(qvel_dim, hidden_dim) if qvel_dim > 0 else None
        self.coss_attention_blocks = nn.ModuleList(
            [AttentionBlock(hidden_dim, dropout=dropout, use_ffn=use_ffn) for _ in range(num_blocks)]
        )
        if self.use_cls_pool:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            nn.init.normal_(self.cls_token, std=0.02)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        if self.use_skip:
            self.obs_skip = nn.Linear(hidden_dim, output_dim)

    def add_latent_action_dim(self, latent_action_dim):
        self.latent_action_dim = latent_action_dim
        self.latent_action_projection = nn.Linear(self.latent_action_dim, self.hidden_dim)

    def forward(self, obs=None, task_emb=None, robot_emb=None, qpos=None, qvel=None, latent_action=None,
                return_factored=False):
        if latent_action is not None:
            tokens = self.latent_action_projection(latent_action).unsqueeze(1)
            skip = tokens.squeeze(1)
            context = []
            was_factored = False
        elif obs is not None:
            obs = self.compute_temporal_features(obs)
            state = self.obs_proj(obs)
            was_factored = state.dim() == 3
            if was_factored:
                skip = state.mean(dim=1)
                if self.entity_positional_encoding:
                    state = state + self.entity_pos[:, :state.size(1)]
                for attn_block in self.entity_self_attention_blocks:
                    state = attn_block(state, state)
                tokens = state
                context_obs = state.clone()
            else:
                skip = state
                tokens = state.unsqueeze(1)
                context_obs = state.unsqueeze(1)
            context = [context_obs]
        else:
            raise ValueError("Either obs or latent_action must be provided")
        if self.use_cls_pool:
            batch = tokens.size(0)
            cls = self.cls_token.expand(batch, -1, -1)
            query = torch.cat([cls, tokens], dim=1)
        else:
            query = tokens
        if task_emb is not None:
            context.append(self.task_emb_proj(task_emb).unsqueeze(1))
        if robot_emb is not None:
            context.append(self.robot_emb_proj(robot_emb).unsqueeze(1))
        if qpos is not None:
            context.append(self.qpos_proj(qpos).unsqueeze(1))
        if qvel is not None:
            context.append(self.qvel_proj(qvel).unsqueeze(1))
        context = torch.cat(context, dim=1)
        for attn_block in self.coss_attention_blocks:
            query = attn_block(query, context)
        skip_out = self.obs_skip(skip) if self.use_skip else None
        if return_factored:
            entity_slice = query[:, 1:] if self.use_cls_pool else query
            per_entity = self.output_layer(self.output_norm(entity_slice))
            if self.use_skip:
                per_entity = per_entity + skip_out.unsqueeze(1)
            if not was_factored:
                per_entity = per_entity.squeeze(1)
            return per_entity
        if self.aggregation == "cls":
            summary = query[:, 0]
        elif self.aggregation == "sum":
            summary = query.sum(dim=1)
        else:  # mean
            summary = query.mean(dim=1)
        pooled = self.output_layer(self.output_norm(summary))
        if self.use_skip:
            pooled = pooled + skip_out
        return pooled
