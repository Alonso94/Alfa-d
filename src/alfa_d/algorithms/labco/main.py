"""LABCO: latent-action behavioural cloning from observation."""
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
from alfa_d.algorithms.labco.model import InverseModel, PolicyNetwork, ActionDecoder

from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Minimum absolute change in any non-robot observation feature for a transition to
# count as moving an object. Entity features are normalised to [-1, 1], so 1e-3 is
# well above float noise and well below any real displacement.
OBJECT_MOTION_EPS = 5e-4


class LABCO(BaseAlgorithm):
    """Latent Behavioral Cloning from Observations (LABCO) Agent.

    LABCO first learns an inverse dynamics model to predict actions between consecutive states
    using agent-collected data. Then it uses this model to label expert demonstration states
    with inferred actions, and trains a policy via supervised learning on those state-action pairs.
    Finally, it interacts with the environment, refining the policy with on-policy data.
    """
    def setup(self):
        # Load the LABCO algorithm configuration
        self.config = self.load_config("configs/algorithm/labco.yaml")
        self.offline_dataloader = self.agent.env.create_dataloader(batch_size=1)
        inverse_model_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.inverse_model = InverseModel(
            encoder=inverse_model_encoder,
            latent_action_dim=self.config["network"]["latent_action_dim"],
            hidden_dims=self.config["network"]["inverse_model_hidden_dims"]*self.num_layers,
            activation=self.config["network"]["activation"]
        ).to(device)
        action_decoder_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.action_decoder = ActionDecoder(
            encoder=action_decoder_encoder,
            action_dim=self.action_dim,
            latent_action_dim=self.config["network"]["latent_action_dim"],
            hidden_dims=self.config["network"]["action_decoder_hidden_dims"],
            activation=self.config["network"]["activation"]
        ).to(device)
        # self.inverse_model = torch.compile(self.inverse_model)
        policy_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.policy_net = PolicyNetwork(
            encoder=policy_encoder,
            latent_action_dim=self.config["network"]["latent_action_dim"],
            hidden_dims=self.config["network"]["policy_hidden_dims"]*self.num_layers,
            activation=self.config["network"]["activation"]
        ).to(device)
        # self.policy_net = torch.compile(self.policy_net)
        # Initialize optimizers
        self.inverse_optimizer = optim.Adam(
            list(self.inverse_model.parameters()) + list(self.action_decoder.parameters()),
            lr=self.config["inverse_model_lr"],
            weight_decay=self.config["weight_decay"],
            eps=1e-5,
        )
        self.policy_optimizer = optim.Adam(
            list(self.policy_net.parameters()),
            lr=self.config["policy_lr"],
            weight_decay=self.config["weight_decay"],
            eps=1e-5,
        )
        # Training hyperparameters
        self.pre_training_transitions = self.config["pre_training_transitions"]
        self._obs_layout_logged = False
        self.alpha = self.config["alpha"]
        # Size of every collection AFTER the initial one. When unset, refinement
        # collections scale with pre_training_transitions (alpha * it), which couples
        # the inverse model's dataset size to the number of policy updates a fixed
        # budget allows -- at budget 100k the 2048 and 50000 settings differ by ~40x in
        # updates. Setting it decouples the two so a coverage sweep varies coverage only.
        self.collection_steps = self.config.get("collection_steps")
        self.inv_model_epochs = self.config["inverse_model_epochs_per_iter"]
        self.inv_model_batch_size = self.config["inverse_model_batch_size"]
        self.policy_batch_size = self.config["policy_batch_size"]
        self.num_policy_updates = self.config["policy_epochs_per_iter"]
        self.entropy_coef = self.config["entropy_coef"]
        self.max_grad_norm = self.config["max_grad_norm"]
        # define metrics for logging
        wandb.define_metric("inverse_model/loss", step_metric="epoch")
        wandb.define_metric("inverse_model/entropy", step_metric="epoch")
        self.inverse_model_epoch = 1
        wandb.define_metric("policy/bc_loss", step_metric="iter")
        wandb.define_metric("policy/entropy", step_metric="iter")
        self.policy_iter = 1

    def run(self):
        if self.transfer_active and self.transfer_profile != "full":
            while self.agent.interaction_steps < self.agent.interaction_budget:
                self.agent.interact(self.collection_steps)
                self._train_action_decoder_transfer()
            return

        # The pre-training collection happens once: a resumed run continues with the
        # per-iteration size.
        collection_steps = (self.pre_training_transitions if self.agent.interaction_steps == 0
                            else (self.collection_steps if self.collection_steps
                                  else int(self.alpha * self.pre_training_transitions)))
        while self.agent.interaction_steps < self.agent.interaction_budget:
            # Clamp to what's left of the budget: pre_training_transitions (2048)
            # exceeds a short real-world fine-tune budget (e.g. 2000), and an
            # uncapped first interact() call would burn the whole budget in one
            # collection pass, leaving room for exactly one update.
            remaining = self.agent.interaction_budget - self.agent.interaction_steps
            self.agent.interact(min(collection_steps, remaining))
            self._train_inverse_model()
            self._label_expert_demonstrations()
            self._train_policy()
            collection_steps = (self.collection_steps if self.collection_steps
                                else int(self.alpha * self.pre_training_transitions))

    def _train_action_decoder_transfer(self):
        """Adapt only latent-to-real action execution from real transitions."""
        self.inverse_model.eval()
        self.action_decoder.train()
        dataloader = DataLoader(
            self.agent.online_buffer,
            batch_size=self.transfer_decoder_batch_size,
            shuffle=True,
        )
        for _ in range(self.transfer_decoder_epochs):
            losses = {"bc_loss": [], "entropy": []}
            for batch in dataloader:
                obs = batch['observation'].to(device)
                next_obs = batch['next_observation'].to(device)
                qpos = batch['qpos'].to(device) if 'qpos' in batch else None
                qvel = batch['qvel'].to(device) if 'qvel' in batch else None
                robot_emb = batch['robot_embedding'].to(device)
                robot_action_dim = batch['robot_action_dim'].to(device)
                actions = batch['actions'].to(device)
                with torch.no_grad():
                    latent_action = self.inverse_model(obs, next_obs)
                _, prediction_info = self.action_decoder(
                    latent_action, robot_emb, qpos=qpos, qvel=qvel,
                    action=actions, robot_action_dim=robot_action_dim,
                    return_info=True,
                )
                bc_loss = -prediction_info['log_prob'].mean()
                entropy = prediction_info['entropy'].mean()
                loss = bc_loss - self.entropy_coef * entropy
                self.action_decoder_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self._trainable_parameters(self.action_decoder), self.max_grad_norm
                )
                self.action_decoder_optimizer.step()
                losses['bc_loss'].append(bc_loss.item())
                losses['entropy'].append(entropy.item())
            wandb.log({
                "iter": self.policy_iter,
                **{
                    f"transfer_decoder/{name}": np.mean(values)
                    for name, values in losses.items() if values
                },
            })
            self.policy_iter += 1
        self.action_decoder.eval()

    def _train_inverse_model(self):
        """Train the inverse dynamics model on collected transitions (states and actions)."""
        self.inverse_model.train()
        self.action_decoder.train()
        dataloader = DataLoader(self.agent.online_buffer,
                                batch_size=self.inv_model_batch_size, shuffle=True)
        # Held-out MSE: the IDM+decoder have not yet trained on this iteration's fresh
        # transitions, so a no-grad pass measures generalization. Computed unconditionally
        # (it was previously gated on a live wandb run) because the object-moving split
        # below is a reported measurement, not only a training diagnostic; logging to
        # wandb remains conditional.
        if True:
            self.inverse_model.eval()
            self.action_decoder.eval()
            ho_se, ho_n = 0.0, 0.0
            mv_se, mv_n, st_se, st_n = 0.0, 0.0, 0.0, 0.0
            with torch.no_grad():
                for batch in dataloader:
                    obs = batch['observation'].to(device)
                    next_obs = batch['next_observation'].to(device)
                    qpos = batch['qpos'].to(device) if 'qpos' in batch else None
                    qvel = batch['qvel'].to(device) if 'qvel' in batch else None
                    robot_emb = batch['robot_embedding'].to(device)
                    robot_action_dim = batch['robot_action_dim'].to(device)
                    actions = batch['actions'].to(device)
                    latent_action = self.inverse_model(obs, next_obs)
                    _, info = self.action_decoder(latent_action, robot_emb, action=actions,
                                                  qpos=qpos, qvel=qvel,
                                                  robot_action_dim=robot_action_dim, return_info=True)
                    m = (torch.arange(actions.size(1), device=device) < robot_action_dim.unsqueeze(1)).float()
                    se = (((info['mean'] - actions) ** 2) * m)
                    ho_se += se.sum().item()
                    ho_n += m.sum().item()
                    # Split the same held-out error by whether the transition moved a
                    # non-robot entity. The observation is [entities, features] with the
                    # robot last, and goal regions never move, so any change outside the
                    # robot token means an object moved. This is the quantity the
                    # coverage argument is about: the inverse model must label
                    # demonstration transitions that move objects, while the learner's
                    # own interaction contains few of them.
                    if not self._obs_layout_logged and obs.dim() >= 3:
                        _d = (next_obs[..., :-1, :] - obs[..., :-1, :]).abs()
                        _mv = _d.reshape(_d.size(0), -1).amax(dim=1)
                        _r = (next_obs[..., -1:, :] - obs[..., -1:, :]).abs()
                        _rb = _r.reshape(_r.size(0), -1).amax(dim=1)
                        qs = [50, 90, 95, 99, 100]
                        print(f"  [IDM heldout] observation batch shape {tuple(obs.shape)}")
                        print("  [IDM heldout] non-robot |delta| percentiles: " + ", ".join(
                            f"p{q}={torch.quantile(_mv, q / 100.0).item():.2e}" for q in qs))
                        print("  [IDM heldout] robot     |delta| percentiles: " + ", ".join(
                            f"p{q}={torch.quantile(_rb, q / 100.0).item():.2e}" for q in qs))
                        self._obs_layout_logged = True
                    # Entities are the second-to-last axis and the robot is the last
                    # entity, so anything changing outside it is object motion. Written
                    # shape-agnostically: the batch may or may not retain an env axis.
                    if obs.dim() >= 3 and obs.size(-2) > 1:
                        d = (next_obs[..., :-1, :] - obs[..., :-1, :]).abs()
                        moved = d.reshape(d.size(0), -1).amax(dim=1)
                        sel = moved > OBJECT_MOTION_EPS
                        mv_se += se[sel].sum().item();  mv_n += m[sel].sum().item()
                        st_se += se[~sel].sum().item(); st_n += m[~sel].sum().item()
            metrics = {'inverse_model/heldout_mse': ho_se / max(ho_n, 1.0)}
            if mv_n or st_n:
                metrics['inverse_model/heldout_mse_object_moving'] = mv_se / max(mv_n, 1.0)
                metrics['inverse_model/heldout_mse_static'] = st_se / max(st_n, 1.0)
                metrics['inverse_model/frac_transitions_object_moving'] = (
                    mv_n / max(mv_n + st_n, 1.0))
                print(f"  [IDM heldout] all={ho_se / max(ho_n, 1.0):.5f} "
                      f"object_moving={mv_se / max(mv_n, 1.0):.5f} (n={mv_n:.0f}) "
                      f"static={st_se / max(st_n, 1.0):.5f} (n={st_n:.0f}) "
                      f"frac_moving={mv_n / max(mv_n + st_n, 1.0):.4f}")
            if wandb.run is not None:
                wandb.log(metrics)
            self.inverse_model.train()
            self.action_decoder.train()
        for epoch in range(self.inv_model_epochs):
            losses = {'bc_loss': [], 'entropy': [], 'total_loss': [], 'train_mse': [], 'grad_norm': []}
            # Mini-batch training
            for batch in dataloader:
                obs = batch['observation'].requires_grad_().to(device)
                next_obs = batch['next_observation'].requires_grad_().to(device)
                qpos = batch['qpos'].requires_grad_().to(device) if 'qpos' in batch else None
                qvel = batch['qvel'].requires_grad_().to(device) if 'qvel' in batch else None
                robot_emb = batch['robot_embedding'].requires_grad_().to(device)
                robot_action_dim = batch['robot_action_dim'].to(device)
                actions = batch['actions'].to(device)
                # obs.register_hook(lambda grad: print(f"Observation grad: {grad.mean()}"))
                latent_action = self.inverse_model(obs, next_obs)
                # latent_action.register_hook(lambda grad: print(f"Inverse model grad: {grad.mean()}"))
                _, prediction_info = self.action_decoder(latent_action, robot_emb, action=actions,
                                                         qpos=qpos, qvel=qvel,
                                                         robot_action_dim=robot_action_dim, return_info=True)
                # Compute loss
                bc_loss = - prediction_info['log_prob'].mean()
                entropy = prediction_info['entropy'].mean()
                loss = bc_loss - self.entropy_coef * entropy
                self.inverse_optimizer.zero_grad()
                loss.backward()
                idm_gn = torch.nn.utils.clip_grad_norm_(self.inverse_model.parameters(), self.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.action_decoder.parameters(), self.max_grad_norm)
                self.inverse_optimizer.step()
                losses['bc_loss'].append(bc_loss.item())
                losses['entropy'].append(entropy.item())
                losses['total_loss'].append(loss.item())
                if wandb.run is not None:
                    with torch.no_grad():
                        m = (torch.arange(actions.size(1), device=device) < robot_action_dim.unsqueeze(1)).float()
                        train_mse = (((prediction_info['mean'] - actions) ** 2) * m).sum() / m.sum().clamp(min=1.0)
                    losses['train_mse'].append(train_mse.item())
                    losses['grad_norm'].append(idm_gn.item())
            # Log average losses for the epoch
            loss_log = {'epoch': self.inverse_model_epoch}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'inverse_model/{key}'] = np.mean(losses[key])
            if wandb.run is not None:
                with torch.no_grad():
                    ls = torch.clamp(self.action_decoder.log_std,
                                     self.action_decoder.log_std_min, self.action_decoder.log_std_max)
                    loss_log['inverse_model/pred_std'] = torch.exp(ls).mean().item()
            wandb.log(loss_log)
            self.inverse_model_epoch += 1
        self.inverse_model.eval()
        self.action_decoder.eval()

    def _label_expert_demonstrations(self):
        """Label expert demonstrations using the trained inverse model."""
        self.agent.offline_buffer.data['latent_actions'] = []
        for traj_idx in range(self.agent.offline_buffer.num_trajs):
            traj = self.agent.offline_buffer.get_trajectory(traj_idx)
            obs = traj['observation'].to(device)
            next_obs = traj['next_observation'].to(device)
            with torch.no_grad():
                actions = self.inverse_model(obs, next_obs)
            self.agent.offline_buffer.data['latent_actions'].append(actions)

    def _train_policy(self):
        """Train the policy network on labeled observations and inferred actions via supervised learning."""
        self.policy_net.train()
        dataloader = DataLoader(self.agent.offline_buffer, 
                                batch_size=self.policy_batch_size, shuffle=True)
        for iter_idx in range(self.num_policy_updates):
            losses = {'bc_loss': [], 'entropy': [], 'total_loss': [], 'latent_mse': [], 'grad_norm': []}
            # Mini-batch training
            for batch in dataloader:
                obs = batch['observation'].requires_grad_().to(device)
                task_emb = batch['task_embedding'].requires_grad_().to(device)
                latent_actions = batch['latent_actions'].to(device)
                # obs.register_hook(lambda grad: print(f"Observation grad: {grad.mean()}"))
                # task_emb.register_hook(lambda grad: print(f"Task embedding grad: {grad.mean()}"))
                _, prediction_info = self.policy_net(obs, task_emb=task_emb, action=latent_actions, return_info=True)
                bc_loss = - prediction_info['log_prob'].mean()
                entropy = prediction_info['entropy'].mean()
                loss = bc_loss - self.entropy_coef * entropy
                self.policy_optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
                self.policy_optimizer.step()
                losses['bc_loss'].append(bc_loss.item())
                losses['entropy'].append(entropy.item())
                losses['total_loss'].append(loss.item())
                if wandb.run is not None:
                    with torch.no_grad():
                        latent_mse = F.mse_loss(prediction_info['mean'], latent_actions)
                    losses['latent_mse'].append(latent_mse.item())
                    losses['grad_norm'].append(grad_norm.item())
            # Log average losses for the epoch
            loss_log = {'iter': self.policy_iter}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'policy/{key}'] = np.mean(losses[key])
            if wandb.run is not None:
                with torch.no_grad():
                    ls = torch.clamp(self.policy_net.log_std,
                                     self.policy_net.log_std_min, self.policy_net.log_std_max)
                    loss_log['policy/pred_std'] = torch.exp(ls).mean().item()
            wandb.log(loss_log)
            self.policy_iter += 1
        self.policy_net.eval()

    def predict_action(self, obs, info=None, actions=None, return_info=False,
                       deterministic=False):
        """Get an action from the policy for a given observation (for environment interaction)."""
        observation = torch.FloatTensor(obs['observation']).to(device)
        task_embedding = torch.FloatTensor(obs['task_embedding']).to(device)
        robot_embedding = torch.FloatTensor(obs['robot_embedding']).to(device)
        qpos = torch.FloatTensor(obs['qpos']).to(device) if 'qpos' in obs else None
        qvel = torch.FloatTensor(obs['qvel']).to(device) if 'qvel' in obs else None
        if return_info and info is not None:
            robot_action_dim = torch.FloatTensor(info['robot_action_dim']).to(device)
            if actions is not None:
                actions = torch.FloatTensor(actions).to(device)
            with torch.no_grad():
                latent_action = self.policy_net(
                    observation, task_embedding, deterministic=deterministic
                )
                action, prediction_info = self.action_decoder(
                    latent_action, robot_embedding,  action=actions,
                    qpos=qpos, qvel=qvel,
                    robot_action_dim=robot_action_dim, return_info=True,
                    deterministic=deterministic,
                )
            action = action.squeeze(0).cpu().numpy()
            prediction_info['robot_action_dim'] = robot_action_dim
            return action, prediction_info
        with torch.no_grad():
            latent_action = self.policy_net(
                observation, task_embedding, deterministic=deterministic
            )
            action = self.action_decoder(
                latent_action, robot_embedding, qpos=qpos, qvel=qvel,
                return_info=False, deterministic=deterministic,
            )
        action = action.squeeze(0).cpu().numpy()
        return action
