import os
import yaml
import numpy as np
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader
from alfa_d.data import CombinedTrajBuffer
import copy

from alfa_d.algorithms.base import BaseAlgorithm
from .model import PolicyNetwork, QNetwork, InverseModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class IQLearn(BaseAlgorithm):
    """IQLearn algorithm for imitation learning from action-less demonstrations."""
    def setup(self):
        """Initialize IQLearn agent: load config, build networks and optimizers."""
        self.config = self.load_config("configs/algorithm/iqlearn.yaml")
        # Inverse model
        self.inverse_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.inverse_model = InverseModel(
            encoder=self.inverse_encoder,
            action_dim=self.action_dim,
            hidden_dims=self.config["network"]["idm_hidden_dims"] * self.num_layers,
            activation=self.config["network"]["activation"],
            action_scale=self.config["network"]["action_scale"],
            action_bias=self.config["network"]["action_bias"],
            param_std=self.config["network"]["param_std"]
        ).to(device)
        # Policy network
        self.policy_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.policy_net = PolicyNetwork(
            encoder=self.policy_encoder,
            action_dim=self.action_dim,
            hidden_dims=self.config["network"]["policy_hidden_dims"] * self.num_layers,
            activation=self.config["network"]["activation"],
            action_scale=self.config["network"]["action_scale"],
            action_bias=self.config["network"]["action_bias"],
            param_std=self.config["network"]["param_std"]
        ).to(device)
        # critic Q-networks (Uses one network not two like in SAC)
        self.q_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.q_net = QNetwork(
            encoder=self.q_encoder,
            action_dim=self.action_dim,
            hidden_dims=self.config["network"]["q_hidden_dims"] * self.num_layers,
            activation=self.config["network"]["activation"]
        ).to(device)
        # Target Q-networks
        self.target_q_net = copy.deepcopy(self.q_net).to(device)
        # Optimizers
        self.inverse_optimizer = optim.Adam(
            list(self.inverse_model.parameters()),
            lr=self.config["idm_lr"],
            weight_decay=self.config["weight_decay"],
            eps=1e-5
        )
        self.q_optimizer = optim.Adam(
            list(self.q_net.parameters()),
            lr=self.config["q_lr"],
            weight_decay=self.config["weight_decay"],
            eps=1e-5
        )
        self.policy_optimizer = optim.Adam(
            list(self.policy_net.parameters()),
            lr=self.config["policy_lr"],
            weight_decay=self.config["weight_decay"],
            eps=1e-5
        )
        # Hyperparameters
        # init inverse model
        self.init_inv_steps = self.config["idm_init_steps"]
        self.init_inv_epochs = self.config["idm_init_epochs"]
        self.inv_model_batch_size = self.config["idm_batch_size"]
        self.entropy_coef = self.config["entropy_coef"]
        # SAC hyperparameters
        self.warmup_steps = self.config["warmup_steps"]
        self.batch_size = self.config["batch_size"]
        self.replay_buffer_size = self.config["replay_buffer_size"]
        self.target_update_interval = self.config["target_update_interval"]
        self.policy_update_interval = self.config["policy_update_interval"]
        self.gamma = self.config["gamma"]
        self.tau = self.config["tau"]
        self.auto_entropy_tuning = self.config["auto_entropy_tuning"]
        self.max_grad_norm = self.config["max_grad_norm"]
        # Regularization parameters
        self.reg_mult = self.config["reg_mult"]
        # Entropy parameters
        self.auto_entropy_tuning = self.config["auto_entropy_tuning"]
        if self.auto_entropy_tuning:
            # Set target entropy to -action_dim as in the original SAC paper
            self.target_entropy = self.config["target_entropy"]
            if self.target_entropy is None:
                self.target_entropy = -1.0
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
        wandb.define_metric("init_inverse_model/*", step_metric="init_inv_epoch")
        wandb.define_metric("inverse_model/*", step_metric="inv_updates")
        self.inverse_model_updates = 1
        wandb.define_metric("actor/*", step_metric="policy_steps")
        self.policy_update_steps = 0
        wandb.define_metric("critic/*", step_metric="critic_steps")
        self.critic_update_steps = 0

    def run(self):
        print("Starting IQLearn training...")
        steps = 0
        # initialize the replay buffer
        self.agent.interact(self.init_inv_steps)
        self.agent.online_step_buffer.append_buffer_data(self.agent.online_buffer)
        # initialize the inverse model
        self._init_inverse_model()
        while self.agent.interaction_steps < self.agent.interaction_budget:
            self.agent.step_env()
            # self._train_inverse_model()
            combined_batch, agent_batch = self._sample_batch()
            self._update_critic(combined_batch)
            if steps > self.warmup_steps and steps % self.policy_update_interval == 0:
                self._update_actor(agent_batch)
            if steps % self.target_update_interval == 0:
                self._update_target_networks()
            steps += 1

    def _init_inverse_model(self):
        """Initialize the inverse dynamics model by training it on initial transitions."""
        """Train the inverse dynamics model on collected transitions (states and actions)."""
        self.inverse_model.train()
        dataloader = DataLoader(self.agent.online_buffer, 
                                batch_size=self.inv_model_batch_size, shuffle=True)
        robot_embeddings = [self.agent.online_buffer.data['robot_embedding'][i][0] for i in range(self.agent.online_buffer.num_trajs)]
        robot_embeddings = torch.stack(robot_embeddings)
        self.robot_embeddings = torch.unique(robot_embeddings, dim=0)
        for epoch in range(self.init_inv_epochs):
            losses = {'bc_loss': [], 'entropy': [], 'total_loss': []}
            # Mini-batch training
            for batch in dataloader:
                obs = batch['observation'].requires_grad_().to(device)
                next_obs = batch['next_observation'].requires_grad_().to(device)
                robot_emb = batch['robot_embedding'].requires_grad_().to(device)
                robot_action_dim = batch['robot_action_dim'].to(device)
                actions = batch['actions'].to(device)
                # obs.register_hook(lambda grad: print(f"Observation grad: {grad.mean()}"))
                # next_obs.register_hook(lambda grad: print(f"Next observation grad: {grad.mean()}"))
                # robot_emb.register_hook(lambda grad: print(f"Robot embedding grad: {grad.mean()}"))
                action, prediction_info = self.inverse_model(obs, next_obs, robot_emb, actions,
                                                         robot_action_dim=robot_action_dim, return_info=True)
                # Compute loss
                bc_loss = - prediction_info['log_prob'].mean()
                entropy = prediction_info['entropy'].mean()
                loss = bc_loss - self.entropy_coef * entropy
                self.inverse_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.inverse_model.parameters(), self.max_grad_norm)
                self.inverse_optimizer.step()
                losses['bc_loss'].append(bc_loss.item())
                losses['entropy'].append(entropy.item())
                losses['total_loss'].append(loss.item())
            # Log average losses for the epoch
            loss_log = {'init_inv_epoch': epoch+1}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'init_inverse_model/{key}'] = np.mean(losses[key])
            wandb.log(loss_log)
        self.inverse_model.eval()

    def _train_inverse_model(self):
        """Train the inverse dynamics model on collected transitions (states and actions)."""
        self.inverse_model.train()            
        batch = self.agent.online_step_buffer.sample(self.inv_model_batch_size)
        obs = batch['observation'].requires_grad_().to(device)
        next_obs = batch['next_observation'].requires_grad_().to(device)
        robot_emb = batch['robot_embedding'].requires_grad_().to(device)
        robot_action_dim = batch['robot_action_dim'].to(device)
        actions = batch['actions'].to(device)
        # obs.register_hook(lambda grad: print(f"Observation grad: {grad.mean()}"))
        # next_obs.register_hook(lambda grad: print(f"Next observation grad: {grad.mean()}"))
        # robot_emb.register_hook(lambda grad: print(f"Robot embedding grad: {grad.mean()}"))
        action, prediction_info = self.inverse_model(obs, next_obs, robot_emb, actions,
                                                    robot_action_dim=robot_action_dim, return_info=True)
        # Compute loss
        bc_loss = - prediction_info['log_prob'].mean()
        entropy = prediction_info['entropy'].mean()
        loss = bc_loss - self.entropy_coef * entropy
        self.inverse_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.inverse_model.parameters(), self.max_grad_norm)
        self.inverse_optimizer.step()
        wandb.log({
            "inverse_model/loss": loss.item(),
            "inverse_model/bc_loss": bc_loss.item(),
            "inverse_model/entropy": entropy.item(),
            "inv_updates": self.inverse_model_updates
        })
        self.inverse_model_updates += 1
        self.inverse_model.eval()

    def _sample_batch(self):
        agent_batch = self.agent.online_step_buffer.sample(self.batch_size)
        expert_batch = self.agent.offline_buffer.sample(self.batch_size)
        # label expert data with actions from inverse model
        robot_emb = self.agent.online_step_buffer.sample_robot_embedding()
        expert_batch['robot_embedding'] = robot_emb.unsqueeze(0).repeat(self.batch_size, 1)
        expert_obs = expert_batch['observation'].to(device)
        expert_next_obs = expert_batch['next_observation'].to(device)
        robot_emb = expert_batch['robot_embedding'].to(device)
        with torch.no_grad():
            action = self.inverse_model(expert_obs, expert_next_obs, robot_emb)
            expert_batch['actions'] = action.detach()
        # add labels to expert and agent data
        expert_batch['label'] = torch.ones(self.batch_size, dtype=torch.bool, device=device)
        agent_batch['label'] = torch.zeros(self.batch_size, dtype=torch.bool, device=device)
        # Combine agent and expert data
        shared_keys = set(agent_batch.keys()).intersection(set(expert_batch.keys()))
        combined_batch = {key: torch.cat([agent_batch[key].to(device), expert_batch[key].to(device)], dim=0) for key in shared_keys}
        # randomly shuffle the combined batch
        indices = torch.randperm(combined_batch['observation'].size(0))
        for key in combined_batch:
            combined_batch[key] = combined_batch[key][indices]
        return combined_batch, agent_batch
    
    def _update_critic(self, batch):
        """Update both Q-networks using SAC loss."""
        self.q_net.train()
        obs = batch['observation'].to(device).requires_grad_()
        next_obs = batch['next_observation'].to(device)
        actions = batch['actions'].to(device).requires_grad_()
        task_emb = batch['task_embedding'].to(device).requires_grad_()
        robot_emb = batch['robot_embedding'].to(device).requires_grad_()
        is_expert = batch['label'].to(device).bool()
        # IQ-Learn loss implementation
        # First term: -E[Q(s,a) - γV(s')] for expert data only
        # Compute Q-values for actual actions (pseudo-actions for expert, real actions for agent)
        with torch.no_grad():
            # Sample next actions from current policy
            next_action, next_info = self.policy_net(
                next_obs, task_emb, robot_emb, return_info=True
            )
            next_log_prob = next_info['log_prob']
            # Compute target Q-values using minimum of two target Q-networks
            target_q = self.target_q_net(next_obs, next_action, task_emb, robot_emb)
            # Add entropy term
            V_next = target_q - self.alpha.detach() * next_log_prob.detach()
            # Compute target values
            y = (self.gamma * V_next).detach()
        current_Q = self.q_net(obs, actions, task_emb, robot_emb)
        rewards = current_Q - y
        expert_reward = rewards[is_expert]
        # # use different divergence function (from DIFO) if chi2_reg is not used
        # phi_grad = 1 / (1+expert_reward)**2 # KL
        # expert_reward = expert_reward * phi_grad
        expert_loss = -expert_reward.mean()
        # Second term: E[V(s) - γV(s')] for all data (expert + agent)
        # Compute V(s) for current states
        with torch.no_grad():
            # Compute V(s) using current policy
            pred_action, pred_info = self.policy_net(obs, task_emb, robot_emb, return_info=True)
            log_prob = pred_info['log_prob']
        Q = self.q_net(obs, pred_action.detach(), task_emb, robot_emb)
        V = Q - self.alpha.detach() * log_prob.detach()
        # value_loss = V - y
        # v0 loss with telescoping trick
        value_loss = (1-self.gamma) * V[is_expert]
        value_loss = value_loss.mean()
        # Chi-squared regularization term (χ² divergence) for expert data only
        # reg_mult = 1/(4*self.alpha.detach()) # from DIFO implementation
        chi2_loss = self.reg_mult * (rewards ** 2).mean()
        # Total IQ-Learn loss
        loss_q = expert_loss + value_loss + chi2_loss
        self.q_optimizer.zero_grad()
        loss_q.backward()
        q_grad_norm = torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.max_grad_norm)
        self.q_optimizer.step()
        if wandb.run is not None:
            wandb.log({
                "critic/q_loss": loss_q.item(),
                "critic/expert_loss": expert_loss.item(),
                "critic/value_loss": value_loss.item(),
                "critic/chi2_loss": chi2_loss.item(),
                # Q magnitude per class and the implied IQ-Learn reward (Q - γV')
                "critic/mean_Q_expert": current_Q[is_expert].mean().item(),
                "critic/mean_Q_agent": current_Q[~is_expert].mean().item(),
                "critic/reward_expert": rewards[is_expert].mean().item(),
                "critic/reward_agent": rewards[~is_expert].mean().item(),
                "critic/target_y": y.mean().item(),
                "critic/q_grad_norm": q_grad_norm.item(),
                "critic_steps": self.critic_update_steps
            })
        self.critic_update_steps += 1
        self.q_net.eval()

    def _update_actor(self, batch):
        """Update policy network using SAC policy loss."""
        self.policy_net.train()
        obs = batch['observation'].to(device).requires_grad_()
        task_emb = batch['task_embedding'].to(device).requires_grad_()
        robot_emb = batch['robot_embedding'].to(device).requires_grad_()
        qpos = batch['qpos'].requires_grad_().to(device) if 'qpos' in batch else None
        qvel = batch['qvel'].requires_grad_().to(device) if 'qvel' in batch else None
        robot_action_dim = batch['robot_action_dim'].to(device)
        # Sample actions from current policy
        # obs.register_hook(lambda grad: print("Observation grad norm:", grad.mean()))
        # task_emb.register_hook(lambda grad: print("Task embedding grad norm:", grad.mean()))
        # robot_emb.register_hook(lambda grad: print("Robot embedding grad norm:", grad.mean()))
        action, info = self.policy_net(
            obs, task_emb, robot_emb, 
            qpos=qpos,
            qvel=qvel,
            robot_action_dim=robot_action_dim, 
            return_info=True
        )
        log_prob = info['log_prob']
        entropy = info['entropy']
        # Compute Q-values for sampled actions (use minimum of two Q-networks)
        q_value = self.q_net(obs, action, task_emb, robot_emb)
        # Policy loss: maximize Q(s,a) - α*log_prob
        policy_loss = (self.alpha.detach() * log_prob - q_value).mean()
        # Update policy
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        p_grad_norm = torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
        self.policy_optimizer.step()
        # Update temperature parameter (alpha) -- training step, runs unconditionally
        alpha_loss = None
        if self.auto_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.alpha = self.log_alpha.exp()
        # diagnostics logged only when a wandb run is live
        if wandb.run is not None:
            with torch.no_grad():
                # fraction of action components pinned near the tanh bound
                saturation = (action.abs() > 0.99 * self.policy_net.action_scale).float().mean()
            log_dict = {
                "policy_steps": self.policy_update_steps,
                "actor/policy_loss": policy_loss.item(),
                "actor/entropy": entropy.mean().item(),
                "actor/q_value": q_value.mean().item(),
                "actor/log_prob": log_prob.mean().item(),
                "actor/action_saturation": saturation.item(),
                "actor/policy_grad_norm": p_grad_norm.item(),
            }
            if self.auto_entropy_tuning:
                log_dict["actor/alpha_loss"] = alpha_loss.item()
                log_dict["actor/alpha"] = self.alpha.item()
            wandb.log(log_dict)
        self.policy_update_steps += 1
        self.policy_net.eval()

    def _update_target_networks(self, tau=None):
        """Soft update target Q-networks."""
        tau = tau or self.tau
        # Update target Q
        for target_param, param in zip(self.target_q_net.parameters(), self.q_net.parameters()):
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