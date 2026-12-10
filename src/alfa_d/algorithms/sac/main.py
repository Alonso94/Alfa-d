"""SAC (Soft Actor-Critic) Agent implementation."""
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
from alfa_d.algorithms.sac.model import PolicyNetwork, QNetwork, ValueNetwork
from alfa_d.encoders import ENCODERS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SAC(BaseAlgorithm):
    """Soft Actor-Critic (SAC) Agent.
    
    Trains a policy using maximum entropy reinforcement learning.
    Includes automatic entropy temperature tuning and soft Q-learning.
    """
    def setup(self):
        """Initialize SAC agent: load config, build networks and optimizers."""
        self.config = self.load_config("configs/algorithm/sac.yaml")
        self.action_dim = self.agent.action_dim
        # Actor network
        self.policy_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.policy_net = PolicyNetwork(
            encoder=self.policy_encoder,
            action_dim=self.action_dim,
            hidden_dims=self.config["network"]["policy_hidden_dims"] * self.num_layers,
            activation=self.config["network"]["activation"]
        ).to(device)
        # Two critic Q-networks (double Q-learning)
        self.q1_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.q1_net = QNetwork(
            encoder=self.q1_encoder,
            action_dim=self.action_dim,
            hidden_dims=self.config["network"]["q_hidden_dims"] * self.num_layers,
            activation=self.config["network"]["activation"]
        ).to(device)
        self.q2_net = copy.deepcopy(self.q1_net).to(device)
        # Target Q-networks
        self.target_q1_net = copy.deepcopy(self.q1_net).to(device)
        self.target_q2_net = copy.deepcopy(self.q2_net).to(device)
        # initalize optimizers
        self.policy_optimizer = optim.Adam(
            list(self.policy_net.parameters()),
            lr=self.config["policy_lr"],
            weight_decay=self.config["weight_decay"]
        )
        self.critic_optimizer = optim.Adam(
            list(self.q1_net.parameters()) + list(self.q2_net.parameters()),
            lr=self.config["q_lr"],
            weight_decay=self.config["weight_decay"]
        )
        # Hyperparameters
        self.warmup_steps = self.config["warmup_steps"]
        self.batch_size = self.config["batch_size"]
        self.gamma = self.config["gamma"]
        self.tau = self.config["tau"]
        self.target_update_interval = self.config["target_update_interval"]
        self.policy_update_interval = self.config["policy_update_interval"]
        self.max_grad_norm = self.config["max_grad_norm"]
        self.reward_scale = self.config["reward_scale"]
        self.agent.online_step_buffer.max_size = self.config["replay_buffer_size"]
        # Entropy parameters
        self.auto_entropy_tuning = self.config["auto_entropy_tuning"]
        if self.auto_entropy_tuning:
            # Set target entropy to -action_dim as in the original SAC paper
            self.target_entropy = self.config["target_entropy"]
            if self.target_entropy is None:
                self.target_entropy = -1
        self.alpha = self.config["alpha"]
        # setup entropy tuning
        if self.auto_entropy_tuning:
            # Create learnable log(alpha) parameter
            self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
            self.alpha = self.log_alpha.exp()
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=self.config["alpha_lr"])
        else:
            self.alpha = torch.tensor(self.alpha, device=device)
        self._update_target_networks(tau=1.0)
        # setup logging
        """Setup W&B logging metrics."""
        wandb.define_metric("SAC/actor/*", step_metric="policy_steps")
        self.policy_update_steps = 0
        wandb.define_metric("SAC/critic/*", step_metric="critic_steps")
        self.critic_update_steps = 0

    def run(self):
        """Train the SAC agent using maximum entropy RL."""
        print("Starting SAC training...")
        steps = 0
        while self.agent.interaction_steps < self.agent.interaction_budget:
            self.agent.step_env()
            batch = self.agent.online_step_buffer.sample(self.batch_size)
            if steps > self.warmup_steps:
                if steps % self.policy_update_interval == 0:
                    self._update_actor(batch)
            self._update_critic(batch)
            if steps % self.target_update_interval == 0:
                self._update_target_networks()
            steps += 1

    def _update_critic(self, batch):
        """Update both Q-networks using SAC loss."""
        self.q1_net.train()
        self.q2_net.train()
        obs = batch['observation'].to(device).requires_grad_()
        next_obs = batch['next_observation'].to(device)
        actions = batch['actions'].to(device).requires_grad_()
        rewards = batch['rewards'].to(device) * self.reward_scale
        dones = batch['dones'].to(device)
        task_emb = batch['task_embedding'].to(device).requires_grad_()
        robot_emb = batch['robot_embedding'].to(device).requires_grad_()
        # Compute target Q-values
        with torch.no_grad():
            # Sample next actions from current policy
            next_action, next_info = self.policy_net(
                next_obs, task_emb, robot_emb, return_info=True
            )
            next_log_prob = next_info['log_prob']
            # Compute target Q-values using minimum of two target Q-networks
            target_q1 = self.target_q1_net(next_obs, next_action, task_emb, robot_emb)
            target_q2 = self.target_q2_net(next_obs, next_action, task_emb, robot_emb)
            target_q = torch.min(target_q1, target_q2)
            # Add entropy term
            target_q = target_q - self.alpha * next_log_prob
            # Compute target values
            target_values = rewards + self.gamma * target_q
        # Q1 loss
        current_q1 = self.q1_net(obs, actions, task_emb, robot_emb)
        q1_loss = F.mse_loss(current_q1, target_values) 
        # Q2 loss
        current_q2 = self.q2_net(obs, actions, task_emb, robot_emb)
        q2_loss = F.mse_loss(current_q2, target_values)
        # critic loss
        critic_loss = q1_loss + q2_loss
        # Update Q-networks
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q1_net.parameters(), self.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(self.q2_net.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()
        # Log critic losses
        wandb.log({
            "critic_steps": self.critic_update_steps,
            "SAC/critic/q1_loss": q1_loss.item(),
            "SAC/critic/q2_loss": q2_loss.item(),
            "SAC/critic/critic_loss": critic_loss.item()
        })
        self.critic_update_steps += 1
        self.q1_net.eval()
        self.q2_net.eval()

    def _update_actor(self, batch):
        """Update policy network using SAC policy loss."""
        self.policy_net.train()
        obs = batch['observation'].to(device).requires_grad_()
        task_emb = batch['task_embedding'].to(device).requires_grad_()
        robot_emb = batch['robot_embedding'].to(device).requires_grad_()
        robot_action_dim = batch['robot_action_dim'].to(device)
        # Sample actions from current policy
        # obs.register_hook(lambda grad: print("Observation grad norm:", grad.mean()))
        # task_emb.register_hook(lambda grad: print("Task embedding grad norm:", grad.mean()))
        # robot_emb.register_hook(lambda grad: print("Robot embedding grad norm:", grad.mean()))
        action, info = self.policy_net(
            obs, task_emb, robot_emb, 
            robot_action_dim=robot_action_dim, return_info=True
        )
        log_prob = info['log_prob']
        entropy = info['entropy']
        # Compute Q-values for sampled actions (use minimum of two Q-networks)
        q1_value = self.q1_net(obs, action, task_emb, robot_emb)
        q2_value = self.q2_net(obs, action, task_emb, robot_emb)
        q_value = torch.min(q1_value, q2_value).squeeze(-1)
        # Policy loss: maximize Q(s,a) - α*log_prob
        policy_loss = (self.alpha.detach() * log_prob - q_value).mean()
        # Update policy
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
        self.policy_optimizer.step()
        log_dict = {
            "policy_steps": self.policy_update_steps,
            "SAC/actor/policy_loss": policy_loss.item(),
            "SAC/actor/entropy": entropy.mean().item(),
        }
        # Update temperature parameter (alpha)
        if self.auto_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.alpha = self.log_alpha.exp()
            log_dict["SAC/actor/alpha_loss"] = alpha_loss.item()
            log_dict["SAC/actor/alpha"] = self.alpha.item()
        wandb.log(log_dict)
        self.policy_update_steps += 1
        self.policy_net.eval()

    def _update_target_networks(self, tau=None):
        """Soft update target Q-networks."""
        tau = tau or self.tau
        # Update target Q1
        for target_param, param in zip(self.target_q1_net.parameters(), self.q1_net.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)
        # Update target Q2
        for target_param, param in zip(self.target_q2_net.parameters(), self.q2_net.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

    def predict_action(self, obs, info=None, return_info=False, deterministic: bool = False):
        """Get an action from the policy for a given observation (`deterministic` -> policy mean at eval)."""
        observation = torch.FloatTensor(obs['observation']).to(device)
        task_embedding = torch.FloatTensor(obs['task_embedding']).to(device)
        robot_embedding = torch.FloatTensor(obs['robot_embedding']).to(device)
        if return_info and info is not None:
            robot_action_dim = torch.FloatTensor(info['robot_action_dim']).to(device)
            with torch.no_grad():
                action, prediction_info = self.policy_net(
                    observation, task_embedding, robot_embedding,
                    robot_action_dim=robot_action_dim, return_info=True,
                    deterministic=deterministic
                )
            action = action.squeeze(0).cpu().numpy()
            prediction_info['robot_action_dim'] = robot_action_dim
            return action, prediction_info
        with torch.no_grad():
            action = self.policy_net(observation, task_embedding, robot_embedding,
                                     deterministic=deterministic)
        action = action.squeeze(0).cpu().numpy()
        return action
