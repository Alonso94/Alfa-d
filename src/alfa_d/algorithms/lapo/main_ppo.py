"""LAPO: latent action policies from observation, with a PPO latent policy."""
import os
import yaml
import numpy as np
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import wandb
import copy

from alfa_d.algorithms.base import BaseAlgorithm
from .model import InverseModel, WorldModel,PolicyNetwork, ActionDecoder, ValueNetwork

from torch.utils.data import DataLoader
from alfa_d.data import interleave_loaders

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class LAPO(BaseAlgorithm):
    """Latent Action Policies (LAPO) Agent.
    
    Learns a latent action space by training inverse and forward dynamics on expert observations only.
    Recovers latent action encodings for expert transitions, then trains a policy to imitate these latent actions.
    """
    def setup(self):
        # Load the LAPO algorithm configuration
        self.config = self.load_config("configs/algorithm/lapo.yaml")
        self.offline_dataloader = self.agent.env.create_dataloader(batch_size=1)
        inverse_model_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.inverse_model = InverseModel(
            encoder=inverse_model_encoder,
            latent_action_dim=self.config["network"]["latent_action_dim"], 
            hidden_dims=self.config["network"]["idm_hidden_dims"]*self.num_layers,
            activation=self.config["network"]["activation"],
            vq_config=self.config["network"]["vq_config"]
        ).to(device)
        world_model_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.world_model = WorldModel(
            encoder=world_model_encoder,
            latent_action_dim=self.config["network"]["latent_action_dim"],
            hidden_dims=self.config["network"]["wm_hidden_dims"]*self.num_layers,
            num_res_blocks=self.config["network"]["wm_residual_blocks"]
        ).to(device)
        # self.inverse_model = torch.compile(self.inverse_model)
        policy_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.latent_policy_net = PolicyNetwork(
            encoder=policy_encoder,
            latent_action_dim=self.config["network"]["latent_action_dim"],
            hidden_dims=self.config["network"]["policy_hidden_dims"]*self.num_layers,
            activation=self.config["network"]["activation"]
        ).to(device)
        self.action_decoder = ActionDecoder(
            encoder=inverse_model_encoder,
            action_dim=self.action_dim,
            latent_action_dim=self.config["network"]["latent_action_dim"],
            hidden_dims=self.config["network"]["action_decoder_hidden_dims"]*self.num_layers,
            activation=self.config["network"]["activation"]
        ).to(device)
        self.value_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.value_net = ValueNetwork(
            encoder=self.value_encoder,
            hidden_dims=self.config["network"]["value_hidden_dims"]*self.num_layers,
            activation=self.config["network"]["activation"]
        ).to(device)
        # self.policy_net = torch.compile(self.policy_net)
        # Initialize optimizers
        self.inverse_optimizer = optim.Adam(
            list(self.inverse_model.parameters()) + list(self.world_model.parameters()),
            lr=self.config["idm_lr"],
            weight_decay=self.config["weight_decay"],
            eps=1e-5,
        )
        self.policy_optimizer = optim.Adam(
            list(self.latent_policy_net.parameters()),
            lr=self.config["policy_lr"],
            weight_decay=self.config["weight_decay"],
            eps=1e-5,
        )
        self.rl_optimizer = optim.Adam(
            list(self.action_decoder.parameters()) + list(self.value_net.parameters()),
            lr=self.config["rl_lr"],
            weight_decay=self.config["weight_decay"], 
            eps = 1e-5,
        )
        # Training hyperparameters
        # idm and forward model training
        self.latent_idm_epochs = self.config["idm_epochs"]
        self.latent_idm_batch_size = self.config["idm_batch_size"]
        # latent bc policy training
        self.latent_bc_epochs = self.config["policy_epochs"]
        self.latent_bc_batch_size = self.config["policy_batch_size"]
        # online fine-tuning
        self.collection_steps = self.config["collection_steps"]
        self.action_decoder_epochs = self.config["action_decoder_epochs"]
        self.action_decoder_batch_size = self.config["action_decoder_batch_size"]
        self.rl_epochs_per_iter = self.config["rl_epochs_per_iter"]
        self.rl_batch_size = self.config["rl_batch_size"]
        self.vq_reward_scale = self.config["vq_reward_scale"]
        self.gamma = self.config["gamma"]
        self.gae_lambda = self.config["gae_lambda"]
        self.clip_range = self.config["clip_range"]
        self.critic_loss_coef = self.config["critic_loss_coef"]
        self.entropy_coef = self.config["entropy_coef"]
        self.max_grad_norm = self.config["max_grad_norm"]
        self.value_clip = self.config["value_clip"]
        # define metrics for logging
        wandb.define_metric("latent_idm/*", step_metric="latent_idm_epoch")
        self.latent_idm_epoch = 1
        wandb.define_metric("latent_bc/*", step_metric="latent_bc_epoch")
        self.latent_bc_epoch = 1
        wandb.define_metric("RL/*", step_metric="rl_epochs")
        self.rl_epochs = 1


    def run(self):
        # skip the one-time offline pretraining when fine-tuning a loaded policy
        # (real transfer, or a warm-started sim curriculum stage) so the loaded
        # latent model is not clobbered.
        skip_pretrain = self.skip_pretrain or (self.transfer_active and self.transfer_profile != "full")
        if not skip_pretrain:
            # stage 1: Pre-train latent inverse dynamics model and policy
            self._train_latent_idm_model()
            print("Latent Inverse Dynamics Model pre-training completed.")
            # stage 2: Train latent policy on labeled expert demonstrations
            self._label_expert_demonstrations()
            print("Expert demonstrations labeled with latent actions.")
            self._train_latent_policy()
            print("Latent Policy pre-training completed.")
        # Online fine-tuning
        # stage 3: Online fine-tuning with interaction
        while self.agent.interaction_steps < self.agent.interaction_budget:
            self.agent.interact(self.collection_steps)
            self._calculate_advantage()
            self._update_actor_critic()

    def _train_latent_idm_model(self):
        """Train the latent inverse dynamics model."""
        self.inverse_model.train()
        self.world_model.train()
        dataloaders = [DataLoader(buffer, batch_size=self.latent_idm_batch_size, shuffle=True)
                       for buffer in self.agent.demo_buffers()]
        steps = 0
        for epoch in range(self.latent_idm_epochs):
            losses = {'total_loss': [], 'mse_loss': [], 'vq_loss': [], 'vq_perplexity': []}
            # Mini-batch training
            for batch in interleave_loaders(dataloaders):
                obs = batch['observation'].requires_grad_().to(device)
                next_obs = batch['next_observation'].requires_grad_().to(device)
                # obs.register_hook(lambda grad: print(f"Observation grad: {grad.mean()}"))
                latent_action, vq_loss, vq_perplexity = self.inverse_model(obs, next_obs)
                # latent_action.register_hook(lambda grad: print(f"Inverse model grad: {grad.mean()}"))
                pred_obs = self.world_model(obs, latent_action)
                # Compute loss
                mse_loss = F.mse_loss(pred_obs, next_obs[:, -1])
                loss = mse_loss + vq_loss
                self.inverse_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.inverse_model.parameters(), self.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.world_model.parameters(), self.max_grad_norm)
                self.inverse_optimizer.step()
                losses['total_loss'].append(loss.item())
                losses['mse_loss'].append(mse_loss.item())
                losses['vq_loss'].append(vq_loss.item())
                losses['vq_perplexity'].append(vq_perplexity.item() if hasattr(vq_perplexity, 'item') else float(vq_perplexity))
            # Log average losses for the epoch
            loss_log = {'latent_idm_epoch': self.latent_idm_epoch}
            for key in losses:
                if len(losses[key]) > 0:
                    loss_log[f'latent_idm/{key}'] = np.mean(losses[key])
            wandb.log(loss_log)
            self.latent_idm_epoch += 1
        self.inverse_model.eval()
        self.world_model.eval()

    def _label_expert_demonstrations(self):
        """Label expert demonstrations using the trained inverse model."""
        for buffer in self.agent.demo_buffers():
            buffer.data['latent_actions'] = []
            for traj_idx in range(buffer.num_trajs):
                traj = buffer.get_trajectory(traj_idx)
                obs = traj['observation'].to(device)
                next_obs = traj['next_observation'].to(device)
                with torch.no_grad():
                    latent_actions = self.inverse_model(obs, next_obs)
                buffer.data['latent_actions'].append(latent_actions)

    def _train_latent_policy(self):
        """Train the policy network on labeled observations and inferred actions via supervised learning."""
        self.latent_policy_net.train()
        dataloaders = [DataLoader(buffer, batch_size=self.latent_bc_batch_size, shuffle=True)
                       for buffer in self.agent.demo_buffers()]
        for epoch in range(self.latent_bc_epochs):
            losses = {'bc_loss': [], 'entropy': [], 'total_loss': []}
            # Mini-batch training
            for batch in interleave_loaders(dataloaders):
                obs = batch['observation'].requires_grad_().to(device)
                task_emb = batch['task_embedding'].requires_grad_().to(device)
                latent_actions = batch['latent_actions'].to(device)
                # obs.register_hook(lambda grad: print(f"Observation grad: {grad.mean()}"))
                # task_emb.register_hook(lambda grad: print(f"Task embedding grad: {grad.mean()}"))
                _, prediction_info = self.latent_policy_net(obs, task_emb=task_emb, action=latent_actions, return_info=True)
                bc_loss = - prediction_info['log_prob'].mean()
                entropy = prediction_info['entropy'].mean()
                loss = bc_loss - self.entropy_coef * entropy
                self.policy_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.latent_policy_net.parameters(), self.max_grad_norm)
                self.policy_optimizer.step()
                losses['bc_loss'].append(bc_loss.item())
                losses['entropy'].append(entropy.item())
                losses['total_loss'].append(loss.item())
            # Log average losses for the epoch
            loss_log = {'latent_bc_epoch': self.latent_bc_epoch}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'latent_policy/{key}'] = np.mean(losses[key])
            wandb.log(loss_log)
            self.latent_bc_epoch += 1
        self.latent_policy_net.eval()

    def _calculate_advantage(self):
        """Compute advantages and returns using Generalized Advantage Estimation (GAE)."""
        self.agent.online_buffer.data['advantages'] = []
        self.agent.online_buffer.data['returns'] = []
        value_error = []
        episode_reward = []
        for traj_idx in range(self.agent.online_buffer.num_trajs):
            traj = self.agent.online_buffer.get_trajectory(traj_idx)
            rewards = traj['rewards'].to(device)
            value = traj['value']
            next_value = torch.cat([value[1:], value[-1:]], dim=0)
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
        self.action_decoder.train()
        self.value_net.train()
        if self.transfer_active and self.transfer_profile != "full":
            # keep the shared (frozen) IDM encoder in eval during decoder-only fine-tune
            self.inverse_model.encoder.eval()
        dataloader = DataLoader(self.agent.online_buffer,
                                batch_size=self.rl_batch_size, shuffle=True)
        for epoch in range(self.rl_epochs_per_iter):
            losses = {
                'actor_loss': [], 'critic_loss': [], 'entropy': [], 'total_loss': [],
            }
            # Mini-batch training
            for batch in dataloader:
                obs = batch['observation'].requires_grad_().to(device)
                task_emb = batch['task_embedding'].requires_grad_().to(device)
                robot_emb = batch['robot_embedding'].requires_grad_().to(device)
                robot_action_dim = batch['robot_action_dim'].to(device)
                actions = batch['actions'].to(device)
                b_log_prob = batch['log_prob'].to(device)
                b_values = batch['value'].to(device)
                gae = batch['advantages'].to(device)
                returns = batch['returns'].to(device)
                self.rl_optimizer.zero_grad()
                # Value network update
                value = self.value_net(obs, task_emb, robot_emb).squeeze(-1)
                loss_critic = F.smooth_l1_loss(value, returns, reduction='none')
                loss_critic = loss_critic.mean()
                # Policy network update
                latent_action = self.latent_policy_net(obs, task_emb)
                action, prediction_info = self.action_decoder(
                    latent_action, robot_emb, action=actions,
                    robot_action_dim=robot_action_dim, return_info=True
                )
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
                    loss_actor + self.critic_loss_coef * loss_critic
                    - self.entropy_coef * entropy
                )
                loss.backward()
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.action_decoder.parameters(), self.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.max_grad_norm)
                # Update networks
                self.rl_optimizer.step()
                losses['actor_loss'].append(loss_actor.item())
                losses['critic_loss'].append(loss_critic.item())
                losses['entropy'].append(entropy.item())
                losses['total_loss'].append(loss.item())
            # Log average losses for the epoch
            loss_log = {"ppo_epochs": self.rl_epochs}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'PPO/{key}'] = np.mean(losses[key])
            wandb.log(loss_log)
            self.rl_epochs += 1
        self.action_decoder.eval()
        self.value_net.eval()

    def predict_action(self, obs, info=None, return_info=False,
                       deterministic=False):
        """Get an action from the policy for a given observation (for environment interaction)."""
        observation = torch.FloatTensor(obs['observation']).to(device)
        task_embedding = torch.FloatTensor(obs['task_embedding']).to(device)
        robot_embedding = torch.FloatTensor(obs['robot_embedding']).to(device)
        if return_info and info is not None:
            robot_action_dim = torch.FloatTensor(info['robot_action_dim']).to(device)
            with torch.no_grad():
                latent_action = self.latent_policy_net(
                    observation, task_embedding, deterministic=deterministic
                )
                action, prediction_info = self.action_decoder(
                    latent_action, robot_embedding, 
                    robot_action_dim=robot_action_dim, return_info=True,
                    deterministic=deterministic,
                )
                value = self.value_net(observation, task_embedding, robot_embedding)
            prediction_info['value'] = value.squeeze()
            prediction_info['latent_action'] = latent_action
            prediction_info['robot_action_dim'] = robot_action_dim
            action = action.squeeze(0).cpu().numpy()
            return action, prediction_info
        with torch.no_grad():
            latent_action = self.latent_policy_net(
                observation, task_embedding, deterministic=deterministic
            )
            action = self.action_decoder(
                latent_action, robot_embedding, return_info=False,
                deterministic=deterministic,
            )
        action = action.squeeze(0).cpu().numpy()
        return action
