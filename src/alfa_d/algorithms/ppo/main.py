"""PPO (Proximal Policy Optimization) Agent implementation."""
import os
import yaml
import numpy as np
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import wandb
import copy

from torch.utils.data import DataLoader

from alfa_d.algorithms.base import BaseAlgorithm
from alfa_d.algorithms.ppo.model import PolicyNetwork, ValueNetwork
from alfa_d.encoders import ENCODERS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PPO(BaseAlgorithm):
    """Proximal Policy Optimization (PPO) Agent.
    
    Trains a policy using environment rewards with PPO update rules.
    Includes GAE for advantage estimation and clipped surrogate objective.
    """
    def setup(self):
        """Initialize PPO agent: load config, build networks and optimizers."""
        self.config = self.load_config("configs/algorithm/ppo.yaml")
        self.value_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.value_net = ValueNetwork(
            encoder=self.value_encoder,
            hidden_dims=self.config["network"]["value_hidden_dims"],
            activation=self.config["network"]["activation"]
        ).to(device)
        self.policy_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.policy_net = PolicyNetwork(
            encoder=self.policy_encoder,
            action_dim=self.action_dim,
            hidden_dims=self.config["network"]["policy_hidden_dims"],
            activation=self.config["network"]["activation"]
        ).to(device)
        # Optimizer
        self.optimizer = optim.Adam(
            list(self.policy_net.parameters()) + list(self.value_net.parameters()),
            lr=self.config["rl_lr"],
            weight_decay=self.config["weight_decay"],
            eps=1e-5,
        )
        # PPO and training hyperparameters
        self.collection_steps = self.config["collection_steps"]
        self.rl_epochs_per_iter = self.config["rl_epochs_per_iter"]
        self.rl_batch_size = self.config["rl_batch_size"]
        self.gamma = self.config["gamma"]
        self.gae_lambda = self.config["gae_lambda"]
        self.clip_range = self.config["clip_range"]
        self.critic_loss_coef = self.config["critic_loss_coef"]
        self.entropy_coef = self.config["entropy_coef"]
        self.max_grad_norm = self.config["max_grad_norm"]
        # Proprioception (qpos/qvel) as encoder context for policy and value.
        # Off in the benchmark protocol; on for the robot-state control experiment.
        self.use_proprio = bool(self.config.get("use_proprio", False))
        self.stores_next_proprio = self.use_proprio
        self.value_clip = self.config.get("value_clip", True)
        # define metrics for logging
        if wandb.run is not None:
            for _m in ["actor_loss", "critic_loss", "entropy", "loss", "episode_reward",
                       "approx_kl", "clip_fraction", "explained_variance",
                       "policy_grad_norm", "value_grad_norm", "policy_std", "ratio"]:
                wandb.define_metric(f"PPO/{_m}", step_metric="ppo_epochs")
        self.ppo_epochs = 1
        # # replay buffer for agent transitions
        # self.encoder.apply(self.init_weights)
        # self.policy_net.apply(self.init_weights)
        # self.value_net.apply(self.init_weights)
        # self.value_encoder.apply(self.init_weights)
    
    def run(self):
        """Train the PPO agent using environment rewards."""
        print("Starting PPO training...")
        # Loop until interaction budget is exhausted
        while self.agent.interaction_steps < self.agent.interaction_budget:
            self.agent.interact(num_steps=self.collection_steps)
            self._calculate_advantage()
            self._update_actor_critic()

    def _calculate_advantage(self):
        """Compute advantages and returns using Generalized Advantage Estimation (GAE)."""
        self.agent.online_buffer.data['advantages'] = []
        self.agent.online_buffer.data['returns'] = []
        value_error = []
        episode_reward = []
        for traj_idx in range(self.agent.online_buffer.num_trajs):
            traj = self.agent.online_buffer.get_trajectory(traj_idx)
            rewards = traj['rewards'].to(device)
            value = traj['value'].to(device)
            # Bootstrap the chunk's last step with V(true next_observation), not a
            # duplicate of the last value -- the chunk may cut mid-episode.
            with torch.no_grad():
                last_next_value = self.value_net(
                    traj['next_observation'][-1:].to(device),
                    traj['task_embedding'][-1:].to(device),
                    traj['robot_embedding'][-1:].to(device),
                    **self._proprio(traj, -1, prefix="next_"),
                ).squeeze(-1)
            next_value = torch.cat([value[1:], last_next_value], dim=0)
            td_errors = rewards + self.gamma * next_value - value
            t = torch.arange(td_errors.size(0), device=device)
            time_diff = t.unsqueeze(0) - t.unsqueeze(1)
            mask = time_diff>=0
            gae_discount = self.gamma * self.gae_lambda
            weights = torch.where(mask, gae_discount ** time_diff, 0.0)
            advantages = torch.mv(weights, td_errors.squeeze())
            # Calculate returns
            returns = advantages + traj["value"]
            self.agent.online_buffer.data['returns'].append(returns)
            # Normalize advantages
            # advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            self.agent.online_buffer.data['advantages'].append(advantages)
            # log value error and episode reward
            V0 = value[0]
            discount_factors = torch.pow(self.gamma, t)
            G = rewards * discount_factors
            G0 = G.sum(dim=-1)
            value_error.append((G0 - V0).abs().item())
            episode_reward.append(rewards.sum().item())
        wandb.log({"PPO/value_error": np.mean(value_error)})
        wandb.log({"PPO/episode_reward": np.mean(episode_reward)})
        
    def _update_actor_critic(self):
        """Update the policy and value networks using PPO."""
        self.policy_net.train()
        self.value_net.train()
        dataloader = DataLoader(self.agent.online_buffer,
                                batch_size=self.rl_batch_size, shuffle=True)
        for epoch in range(self.rl_epochs_per_iter):
            losses = {'actor_loss': [], 'critic_loss': [], 'entropy': [], 'total_loss': [],
                      'approx_kl': [], 'clip_fraction': [], 'explained_variance': [],
                      'policy_grad_norm': [], 'value_grad_norm': [], 'ratio': []}
            # Mini-batch training
            for batch in dataloader:
                obs = batch['observation'].to(device)
                task_emb = batch['task_embedding'].to(device)
                robot_emb = batch['robot_embedding'].to(device)
                robot_action_dim = batch['robot_action_dim'].to(device)
                actions = batch['actions'].to(device)
                b_log_prob = batch['log_prob'].to(device)
                b_values = batch['value'].to(device)
                gae = batch['advantages'].to(device)
                returns = batch['returns'].to(device)
                proprio = self._proprio(batch)
                self.optimizer.zero_grad()
                # Value network update
                value = self.value_net(obs, task_emb, robot_emb, **proprio).squeeze(-1)
                if self.value_clip:
                    # Clipped value loss
                    value_clipped = b_values + (value - b_values).clamp(-self.clip_range, self.clip_range)
                    value_loss = F.smooth_l1_loss(value, returns, reduction='none')
                    value_loss_clipped = F.smooth_l1_loss(value_clipped, returns, reduction='none')
                    loss_critic = 0.5 * torch.max(value_loss, value_loss_clipped)
                else:
                    loss_critic = F.smooth_l1_loss(value, returns, reduction='none')
                loss_critic = loss_critic.mean()
                # Policy network update
                action, prediction_info = self.policy_net(obs, task_emb, robot_emb, actions,
                                                          robot_action_dim=robot_action_dim, return_info=True,
                                                          **proprio)
                # Calculate ratio and loss
                a_log_prob = prediction_info['log_prob']
                ratio = torch.exp(a_log_prob - b_log_prob)
                gae = (gae - gae.mean()) / (gae.std() + 1e-8)  # normalize GAE
                loss_actor1 = ratio * gae
                loss_actor2 = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * gae
                loss_actor = -torch.min(loss_actor1, loss_actor2)
                loss_actor = loss_actor.mean()
                # Entropy regularization
                entropy = prediction_info['entropy'].mean()
                # Combined loss
                loss = (
                    loss_actor
                    + self.critic_loss_coef * loss_critic
                    - self.entropy_coef * entropy
                )
                loss.backward()
                # Gradient clipping (clip_grad_norm_ returns the pre-clip total norm)
                policy_grad_norm = torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
                value_grad_norm = torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.max_grad_norm)
                # Update networks
                self.optimizer.step()
                losses['actor_loss'].append(loss_actor.item())
                losses['critic_loss'].append(loss_critic.item())
                losses['entropy'].append(entropy.item())
                losses['total_loss'].append(loss.item())
                # --- diagnostics: computed/logged only when a wandb run is live ---
                if wandb.run is not None:
                    with torch.no_grad():
                        log_ratio = a_log_prob - b_log_prob
                        # Schulman k3 estimator: low-variance, always >= 0
                        approx_kl = ((torch.exp(log_ratio) - 1.0) - log_ratio).mean()
                        clip_fraction = ((ratio - 1.0).abs() > self.clip_range).float().mean()
                        explained_variance = (1.0 - (returns - value).var() / (returns.var() + 1e-8))
                    losses['approx_kl'].append(approx_kl.item())
                    losses['clip_fraction'].append(clip_fraction.item())
                    losses['explained_variance'].append(explained_variance.item())
                    losses['policy_grad_norm'].append(policy_grad_norm.item())
                    losses['value_grad_norm'].append(value_grad_norm.item())
                    losses['ratio'].append(ratio.mean().item())
            # Log average losses for the epoch
            loss_log = {"ppo_epochs": self.ppo_epochs}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'PPO/{key}'] = np.mean(losses[key])
            # mean policy std across action dims (logged only with a live wandb run)
            if wandb.run is not None:
                with torch.no_grad():
                    log_std = torch.clamp(self.policy_net.log_std,
                                          self.policy_net.log_std_min, self.policy_net.log_std_max)
                    loss_log['PPO/policy_std'] = torch.exp(log_std).mean().item()
            wandb.log(loss_log)
            self.ppo_epochs += 1
        self.policy_net.eval()
        self.value_net.eval()
        
    def _proprio(self, source, index=None, prefix=""):
        """qpos/qvel keyword arguments from a batch, trajectory or observation dict
        (`index` selects one step, kept as a batch of one); empty when disabled."""
        if not self.use_proprio:
            return {}
        out = {}
        for key in ("qpos", "qvel"):
            value = torch.as_tensor(source[prefix + key]).float()
            if index is not None:
                value = value[index:][:1] if index >= 0 else value[index:]
            out[key] = value.to(device)
        return out

    def predict_action(self, obs, info=None, return_info=False, deterministic=False):
        """Get an action from the policy for a given observation (for environment interaction).
        deterministic=True uses the policy mean (for evaluation)."""
        observation = torch.FloatTensor(obs['observation']).to(device)
        task_embedding = torch.FloatTensor(obs['task_embedding']).to(device)
        robot_embedding = torch.FloatTensor(obs['robot_embedding']).to(device)
        proprio = self._proprio(obs)
        if return_info and info is not None:
            robot_action_dim = torch.FloatTensor(info['robot_action_dim']).to(device)
            with torch.no_grad():
                action, prediction_info = self.policy_net(observation, task_embedding, robot_embedding,
                                                          robot_action_dim=robot_action_dim, return_info=True,
                                                          deterministic=deterministic, **proprio)
                value = self.value_net(observation, task_embedding, robot_embedding, **proprio)
            prediction_info['value'] = value.squeeze()
            prediction_info['robot_action_dim'] = robot_action_dim
            action = action.squeeze(0).cpu().numpy()
            return action, prediction_info
        with torch.no_grad():
            action = self.policy_net(observation, task_embedding, robot_embedding, deterministic=deterministic,
                                     **proprio)
        action = action.squeeze(0).cpu().numpy()
        return action
