"""GAIFO (Generative Adversarial Imitation from Observation) Agent implementation."""
import os
import yaml
import numpy as np
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import wandb
from tqdm import trange
import random
import copy
from torch.utils.data import DataLoader
from alfa_d.data import CombinedTrajBuffer

from alfa_d.algorithms.base import BaseAlgorithm
from alfa_d.algorithms.gaifo.model import Discriminator, PolicyNetwork, ValueNetwork
from alfa_d.encoders import ENCODERS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class GAIFO(BaseAlgorithm):
    """Generative Adversarial Imitation from Observation (GAIFO) Agent.
    
    Trains a discriminator to differentiate expert vs agent observations, and uses 
    the discriminator's feedback as a reward to train a policy (with a value baseline) via PPO.
    Only state observations are used (no expert actions).
    """
    def _rl_encoder(self):
        """Encoder for the policy and value networks. `policy_encoder` in the config
        swaps its type for the state-encoding control; the discriminator always
        keeps the run's encoder, so the imitation signal is unchanged."""
        name = self.config.get("policy_encoder")
        if not name or name == self.agent.encoder_type:
            return copy.deepcopy(self.agent.encoder).to(device)
        return self.agent.build_encoder(name)[0].to(device)

    def setup(self):
        """Initialize GAIFO agent: load config, build networks and optimizers."""
        self.config = self.load_config("configs/algorithm/gaifo.yaml")
        self.value_encoder = self._rl_encoder()
        self.value_net = ValueNetwork(
            encoder=self.value_encoder,
            hidden_dims=self.config["network"]["value_hidden_dims"]*self.num_layers,
            activation=self.config["network"]["activation"]
        ).to(device)
        self.policy_encoder = self._rl_encoder()
        self.policy_net = PolicyNetwork(
            encoder=self.policy_encoder,
            action_dim=self.action_dim,
            hidden_dims=self.config["network"]["policy_hidden_dims"]*self.num_layers,
            activation=self.config["network"]["activation"],
            init_log_std=self.config["network"]["init_log_std"]
        ).to(device)
        self.disc_encoder = copy.deepcopy(self.agent.encoder)
        # self.disc_encoder.obs_layers = 1
        self.discriminator = Discriminator(
            encoder = self.disc_encoder, 
            hidden_dims=self.config["network"]["discriminator_hidden_dims"]*self.num_layers,
            use_spectral_norm=self.config["network"]["use_spectral_norm"]
        ).to(device)
        # Optimizers
        self.disc_optimizer = optim.Adam(
            list(self.discriminator.parameters()),
            lr=self.config["discriminator_lr"],
            weight_decay=self.config["weight_decay"],
            eps = 1e-5,
        )
        self.disc_lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.disc_optimizer, 
            T_max=self.config["discriminator_epochs_per_iter"] * self.agent.interaction_budget // self.config["collection_steps"],
            eta_min=1e-5
        )
        self.rl_optimizer = optim.Adam(
            list(self.policy_net.parameters()) + list(self.value_net.parameters()),
            lr=self.config["rl_lr"],
            weight_decay=self.config["weight_decay"], 
            eps = 1e-5,
        )
        self.rl_lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.rl_optimizer, 
            T_max=self.config["rl_epochs_per_iter"] * self.agent.interaction_budget // self.config["collection_steps"],
            eta_min=1e-5
        )
        # Loss functions
        self.disc_loss_fn = nn.BCEWithLogitsLoss()   # binary cross-entropy for discriminator
        # PPO and training hyperparameters
        self.collection_steps = self.config["collection_steps"]
        self.discriminator_update_freq = self.config["discriminator_update_freq"]
        self.discriminator_epochs_per_iter = self.config["discriminator_epochs_per_iter"]
        self.disc_batch_size = self.config["discriminator_batch_size"]
        self.rl_epochs_per_iter = self.config["rl_epochs_per_iter"]
        self.rl_batch_size = self.config["rl_batch_size"]
        self.use_rl_scheduler = self.config["use_lr_scheduler"]
        self.gamma = self.config["gamma"]
        self.gae_lambda = self.config["gae_lambda"]
        self.clip_range = self.config["clip_range"]
        self.critic_loss_coef = self.config["critic_loss_coef"]
        self.entropy_coef = self.config["entropy_coef"]
        self.max_grad_norm = self.config["max_grad_norm"]
        self.value_clip = self.config["value_clip"]
        self.add_progress = self.config['add_progress']
        self.add_noise = self.config['add_noise']
        # define metrics for logging
        wandb.define_metric("discriminator/loss", step_metric="d_epoch")
        self.discriminator_epochs = 1
        wandb.define_metric("RL/actor_loss", step_metric="rl_epochs")
        wandb.define_metric("RL/critic_loss", step_metric="rl_epochs")
        wandb.define_metric("RL/entropy", step_metric="rl_epochs")
        wandb.define_metric("RL/loss", step_metric="rl_epochs")
        self.rl_epochs = 1
    
    def run(self):
        """Train the GAIFO agent using adversarial imitation and PPO updates."""
        print("Training GAIFO Agent...")
        # Loop until interaction budget is exhausted
        i=0
        while self.agent.interaction_steps < self.agent.interaction_budget:
            self.agent.interact(self.collection_steps)
            self._label_transitions()
            self._calculate_advantage()
            self._update_actor_critic()
            if i % self.discriminator_update_freq == 0:
                self._update_discriminator()
            i += 1

    def _combine_batch(self, agent_batch, expert_batch):
        """Combine agent and expert batches into a single batch."""
        agent_batch['label'] = torch.zeros((len(agent_batch['observation']),), dtype=torch.bool)
        expert_batch['label'] = torch.ones((len(expert_batch['observation']),), dtype=torch.bool)
        # Combine agent and expert data
        shared_keys = set(agent_batch.keys()).intersection(set(expert_batch.keys()))
        combined_batch = {key: torch.cat([agent_batch[key], expert_batch[key]], dim=0).to(device) for key in shared_keys}
        # randomly shuffle the combined batch
        indices = torch.randperm(combined_batch['observation'].size(0))
        for key in combined_batch:
            combined_batch[key] = combined_batch[key][indices]
        return combined_batch

    def _update_discriminator(self):
        """Update the discriminator network using expert and agent observations."""
        self.discriminator.train()
        online_dataloader = DataLoader(self.agent.online_buffer, batch_size=self.disc_batch_size, shuffle=True)
        expert_dataloader = DataLoader(self.agent.offline_buffer, batch_size=self.disc_batch_size, shuffle=True)
        for epoch in range(self.discriminator_epochs_per_iter):
            losses = {'bce_loss':[], 'progress_loss':[],
                      'expert_acc':[], 'agent_acc':[], 'logit_gap':[], 'disc_grad_norm':[]}
            for agent_batch, expert_batch in zip(online_dataloader, expert_dataloader):
                batch = self._combine_batch(agent_batch, expert_batch)
                obs = batch['observation'].requires_grad_().to(device)
                task_emb = batch['task_embedding'].requires_grad_().to(device)
                labels = batch['label'].to(device).float()
                # gt_progress = batch['progress'].to(device).float()
                logits, progress = self.discriminator(obs, task_emb)
                bce_loss = self.disc_loss_fn(logits.squeeze(), labels)
                loss = bce_loss
                # if self.add_progress:
                #     progress_loss = F.mse_loss(progress, gt_progress)
                #     # mask progress by labels to consider only expert transitions
                #     progress_loss = (progress_loss * labels).mean()
                #     loss += progress_loss
                self.disc_optimizer.zero_grad()
                loss.backward()
                disc_grad_norm = torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.max_grad_norm)
                self.disc_optimizer.step()
                losses["bce_loss"].append(loss.item())
                # --- discriminator diagnostics (logged only with a live wandb run) ---
                if wandb.run is not None:
                    with torch.no_grad():
                        logit_flat = logits.squeeze()
                        pred_expert = (logit_flat > 0).float()
                        em = labels == 1
                        am = labels == 0
                        if em.any():
                            losses['expert_acc'].append(pred_expert[em].mean().item())
                        if am.any():
                            losses['agent_acc'].append((1.0 - pred_expert[am]).mean().item())
                        if em.any() and am.any():
                            losses['logit_gap'].append(
                                (logit_flat[em].mean() - logit_flat[am].mean()).item())
                        losses['disc_grad_norm'].append(disc_grad_norm.item())
                # if self.add_progress:
                #     losses["progress_loss"].append(progress_loss.item())
            if self.use_rl_scheduler:
                self.disc_lr_scheduler.step()
            # Log average losses for the epoch
            loss_log = {"d_epochs": self.discriminator_epochs}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'discriminator/{key}'] = np.mean(losses[key])
            loss_log["discriminator/lr"] = self.disc_lr_scheduler.get_last_lr()[0]
            wandb.log(loss_log)
            self.discriminator_epochs += 1
        self.discriminator.eval()

    def _label_transitions(self):
        self.agent.online_buffer.data['d_rewards'] = []
        _diag = wandb.run is not None  # discriminator reward stats only with wandb
        rew_mean, rew_sat, agent_score = [], [], []
        for traj_idx in range(self.agent.online_buffer.num_trajs):
            traj = self.agent.online_buffer.get_trajectory(traj_idx)
            obs = traj['observation'].to(device)
            task_emb = traj['task_embedding'].to(device)
            with torch.no_grad():
                logits, progress = self.discriminator(obs, task_emb)
            logits = F.sigmoid(logits).squeeze(-1)
            reward = - torch.log(1-logits + 1e-9)
            # reward = torch.log(logits + 1e-9)
            if self.add_progress:
                reward *= (1.0+progress)
            self.agent.online_buffer.data['d_rewards'].append(reward.detach())
            # reward signal health: mean magnitude + saturation fraction
            if _diag:
                rew_mean.append(reward.mean().item())
                rew_sat.append((logits > 0.9).float().mean().item())
                agent_score.append(logits.mean().item())
        if _diag:
            wandb.log({
                "discriminator/reward_mean": np.mean(rew_mean),
                "discriminator/reward_saturation": np.mean(rew_sat),
                "discriminator/agent_score": np.mean(agent_score),
            })

    def _calculate_advantage(self):
        """Compute advantages and returns using Generalized Advantage Estimation (GAE)."""
        self.agent.online_buffer.data['advantages'] = []
        self.agent.online_buffer.data['returns'] = []
        value_error = []
        episode_reward = []
        for traj_idx in range(self.agent.online_buffer.num_trajs):
            traj = self.agent.online_buffer.get_trajectory(traj_idx)
            rewards = traj['d_rewards']
            value = traj['value']
            # Bootstrap the chunk's last step with V(true next_observation), not a
            # duplicate of the last value -- the chunk may cut mid-episode.
            # GAIFO's ValueNetwork (unlike PPO's) doesn't take robot_emb -- see
            # the other self.value_net(...) calls in this file.
            with torch.no_grad():
                last_next_value = self.value_net(
                    traj['next_observation'][-1:].to(device),
                    traj['task_embedding'][-1:].to(device),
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
                obs = batch['observation'].requires_grad_().to(device)
                task_emb = batch['task_embedding'].requires_grad_().to(device)
                robot_emb = batch['robot_embedding'].requires_grad_().to(device)
                qpos = batch['qpos'].requires_grad_().to(device) if 'qpos' in batch else None
                qvel = batch['qvel'].requires_grad_().to(device) if 'qvel' in batch else None
                robot_action_dim = batch['robot_action_dim'].to(device)
                actions = batch['actions'].to(device)
                b_log_prob = batch['log_prob'].to(device)
                b_values = batch['value'].to(device)
                gae = batch['advantages'].to(device)
                returns = batch['returns'].to(device)
                # discrete = all(batch['discrete'])
                self.rl_optimizer.zero_grad()
                # Value network update
                value = self.value_net(obs, task_emb).squeeze(-1)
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
                action, prediction_info = self.policy_net(obs, task_emb, robot_emb, qpos=qpos, qvel=qvel,
                                                            # discrete=discrete,
                                                          action=actions, robot_action_dim=robot_action_dim, return_info=True)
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
                loss = loss_actor + self.critic_loss_coef * loss_critic - self.entropy_coef * entropy
                loss.backward()
                # Gradient clipping (clip_grad_norm_ returns the pre-clip total norm)
                policy_grad_norm = torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
                value_grad_norm = torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.max_grad_norm)
                # Update networks
                self.rl_optimizer.step()
                losses['actor_loss'].append(loss_actor.item())
                losses['critic_loss'].append(loss_critic.item())
                losses['entropy'].append(entropy.item())
                losses['total_loss'].append(loss.item())
                # --- PPO diagnostics (logged only with a live wandb run) ---
                if wandb.run is not None:
                    with torch.no_grad():
                        log_ratio = a_log_prob - b_log_prob
                        approx_kl = ((torch.exp(log_ratio) - 1.0) - log_ratio).mean()
                        clip_fraction = ((ratio - 1.0).abs() > self.clip_range).float().mean()
                        explained_variance = (1.0 - (returns - value).var() / (returns.var() + 1e-8))
                    losses['approx_kl'].append(approx_kl.item())
                    losses['clip_fraction'].append(clip_fraction.item())
                    losses['explained_variance'].append(explained_variance.item())
                    losses['policy_grad_norm'].append(policy_grad_norm.item())
                    losses['value_grad_norm'].append(value_grad_norm.item())
                    losses['ratio'].append(ratio.mean().item())
            if self.use_rl_scheduler:
                self.rl_lr_scheduler.step()
            # Log average losses for the epoch
            loss_log = {"ppo_epochs": self.rl_epochs}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'PPO/{key}'] = np.mean(losses[key])
            # The conservative transfer profile sets rl_lr_scheduler: null (its LR
            # groups are fixed), so read the live LR off the optimizer instead of
            # assuming a scheduler exists -- .step() above is already guarded.
            loss_log["PPO/lr"] = (self.rl_lr_scheduler.get_last_lr()[0]
                                  if self.rl_lr_scheduler is not None
                                  else self.rl_optimizer.param_groups[0]["lr"])
            if wandb.run is not None:
                with torch.no_grad():
                    log_std = torch.clamp(self.policy_net.log_std,
                                          self.policy_net.log_std_min, self.policy_net.log_std_max)
                    loss_log['PPO/policy_std'] = torch.exp(log_std).mean().item()
            wandb.log(loss_log)
            self.rl_epochs += 1
        self.policy_net.eval()
        self.value_net.eval()

    def predict_action(self, obs, info=None, actions=None, return_info=False,
                       deterministic=False):
        """Get an action from the policy for a given observation (for environment interaction)."""
        observation = torch.FloatTensor(obs['observation']).to(device)
        task_embedding = torch.FloatTensor(obs['task_embedding']).to(device)
        robot_embedding = torch.FloatTensor(obs['robot_embedding']).to(device)
        qpos = torch.FloatTensor(obs['qpos']).to(device) if 'qpos' in obs else None
        qvel = torch.FloatTensor(obs['qvel']).to(device) if 'qvel' in obs else None
        discrete = False
        if return_info and info is not None:
            robot_action_dim = torch.FloatTensor(info['robot_action_dim']).to(device)
            if actions is not None:
                if discrete:
                    actions = torch.LongTensor(actions).to(device)
                else:
                    actions = torch.FloatTensor(actions).to(device)
            with torch.no_grad():
                action, prediction_info = self.policy_net(observation, task_embedding, robot_embedding, qpos=qpos, qvel=qvel,
                                                          discrete=discrete,
                                                          action=actions, robot_action_dim=robot_action_dim,
                                                          return_info=True, deterministic=deterministic)
                value = self.value_net(observation, task_embedding)
            prediction_info['value'] = value.squeeze()
            prediction_info['robot_action_dim'] = robot_action_dim
            # prediction_info['discrete'] = info['robot'] == 'discrete'
            action = action.squeeze(0).cpu().numpy()
            return action, prediction_info
        with torch.no_grad():
            action = self.policy_net(
                observation, task_embedding, robot_embedding,
                qpos=qpos, qvel=qvel, deterministic=deterministic,
            )
        action = action.squeeze(0).cpu().numpy()
        return action
