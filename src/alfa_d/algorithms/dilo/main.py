"""DILO adaptation for imitation from observations in Alfa‑d.

This algorithm implements a version of the Dual Imitation
Learning from Observations (DILO) framework.  It removes the need for a
discriminator and instead learns a value and Q‑function directly from
state transitions.  A weighted behavioural cloning (BC) objective is
used to train the policy, where weights are derived from the temporal
difference (TD) residual of the learned value function via an
``f_prime_inverse`` mapping.  The Q network approximates the
discounted return between consecutive states and is updated via
temporal difference regression.  Optionally, target networks are
maintained for the Q and value functions to stabilise training.

The implementation follows the same coding style as the rest of the
Alfa‑d codebase: separate encoders for each network (unless shared),
independent optimizers and learning rate schedulers, and wandb
logging of training metrics.  It is intentionally simplified and does
not reproduce the full algorithm presented in the DILO paper, but
provides a reasonable approximation tailored to the imitation from
observations setting.
"""

from __future__ import annotations

import copy
import yaml
import numpy as np
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import wandb

from alfa_d.algorithms.base import BaseAlgorithm
from .model import TwinQNetwork, PolicyNetwork

# Select device based on CUDA availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EXP_ADV_MAX = 100 # Maximum advantage


def _log_diag(losses, **kw):
    """Append scalar diagnostics into the running losses dict (keys auto-created)."""
    for k, v in kw.items():
        losses.setdefault(k, []).append(float(v))


def _w_stats(w):
    """Importance-weight diagnostics for DICE weighted-BC.

    w_ess is the effective-sample-size fraction in [0, 1]: 1.0 means uniform
    weights, near 0 means a handful of states dominate the BC objective.
    """
    w = w.detach()
    n = w.numel()
    s1, s2 = w.sum(), w.pow(2).sum()
    return {
        'w_mean': w.mean(), 'w_max': w.max(),
        'w_ess': s1 * s1 / (s2 * n + 1e-12),
        'w_zero_frac': (w <= 1e-6).float().mean(),
    }

class DILO(BaseAlgorithm):
    """Simplified DILO algorithm adapted for imitation from observations."""

    def setup(self) -> None:
        """Initialise networks, optimizers and hyper‑parameters for DILO."""
        # Load algorithm configuration
        self.config = self.load_config("configs/algorithm/dilo.yaml")
        # Q network
        self.q_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.q_net = TwinQNetwork(
            encoder=self.q_encoder,
            hidden_dims=self.config["network"]["q_hidden_dims"] * self.num_layers,
            activation=self.config["network"]["activation"],
        ).to(device)
        self.q_target = copy.deepcopy(self.q_net).to(device)
        # Policy network also gets its own encoder copy.  Although sharing the
        # encoder between policy and value could reduce parameters, keeping
        # them separate avoids accidental gradient coupling.  The
        # ``init_log_std`` controls the initial exploration noise.
        self.policy_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.policy_net = PolicyNetwork(
            encoder=self.policy_encoder,
            action_dim=self.action_dim,
            hidden_dims=self.config["network"]["policy_hidden_dims"] * self.num_layers,
            activation=self.config["network"]["activation"],
            init_log_std=self.config["network"].get("init_log_std", -0.5),
        ).to(device)
        # Optimizers for each subproblem.  Weight decay is optional and can be
        # configured in the YAML file.  Using separate optimizers allows
        # independent learning rates.
        wd = self.config.get("weight_decay", 0.0)
        self.q_optimizer = optim.Adam(
            self.q_net.parameters(),
            lr=self.config["q_lr"],
            weight_decay=wd,
            eps=1e-5,
        )
        self.policy_optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=self.config["policy_lr"],
            weight_decay=wd,
            eps=1e-5,
        )
        # Optional schedulers
        self.use_lr_scheduler = self.config.get("use_lr_scheduler", False)
        if self.use_lr_scheduler:
            total_iters = max(1, self.agent.interaction_budget // self.config["collection_steps"])
            total_steps = total_iters * self.config["update_epochs"]
            self.q_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.q_optimizer, T_max=max(1, total_steps), eta_min=1e-5
            )
            self.policy_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.policy_optimizer, T_max=max(1, total_steps), eta_min=1e-5
            )
        # Hyper‑parameters
        # Hyperparameters controlling update frequencies and scaling factors
        self.collection_steps = self.config["collection_steps"]
        self.update_epochs = self.config["update_epochs"]
        self.batch_size = self.config["batch_size"]
        self.policy_batch_size = self.config["policy_batch_size"]
        self.policy_epochs = self.config["policy_epochs"]
        self.gamma = self.config["gamma"]
        self.max_grad_norm = self.config["max_grad_norm"]
        self.joint_update = self.config["joint_update"]
        # ODICE specific hyper-parameters
        self.Lambda = self.config["lambda"]
        self.beta = self.config["beta"]
        self.eta = self.config["eta"]
        self.tau = self.config["tau"]
        self.temperature = self.config["policy_temperature"]
        # Entropy parameters
        self.auto_entropy_tuning = self.config["auto_entropy_tuning"]
        if self.auto_entropy_tuning:
            # Set target entropy to -action_dim as in the original SAC paper
            self.target_entropy = self.config["target_entropy"]
            if self.target_entropy is None:
                # entropy per action dim (entropy is normalized by dimensions)
                self.target_entropy = -1.0
        self.alpha = self.config["alpha"]
        # define log metrics
        wandb.define_metric("value/*", step_metric="v_updates")
        wandb.define_metric("policy/*", step_metric="p_updates")
        self.v_updates = 1
        self.p_updates = 1
        # f-divergence functions
        self._f = self.config.get("f", "chi")  # Default to chi-squared divergence
        if self._f == 'chi':
            self._f_fn = lambda x: 0.5 * (x - 1) ** 2
            self._f_star_prime = lambda x: F.softplus(x) # torch.relu(x + 1)
            self._f_star = lambda x: 0.5 * x ** 2 + x 
        elif self._f == 'kl':
            self._f_fn = lambda x: x * torch.log(x + 1e-10)
            self._f_star = lambda x: torch.exp(x - 1)
            self._f_star_prime = lambda x: torch.exp(x - 1)
        # setup entropy tuning
        if self.auto_entropy_tuning:
            # Create learnable log(alpha) parameter, starting from the configured alpha.
            self.log_alpha = torch.tensor([float(np.log(self.alpha))], requires_grad=True, device=device)
            self.alpha = self.log_alpha.exp()
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=self.config["alpha_lr"])
        else:
            self.alpha = torch.tensor(self.alpha, device=device)
        # Initialize target network
        self._update_target_networks(tau=1.0)

    def run(self) -> None:
        """Execute the training loop until the interaction budget is exhausted."""
        print("Training DILO Agent...")
        self._adapt_buffer(expert=True)
        while self.agent.interaction_steps < self.agent.interaction_budget:
            self.agent.interact(self.collection_steps)
            self._adapt_buffer()
            if self.joint_update:
                self._update_value_policy()
            else:
                self._update_value()
                self._update_policy()

    def _adapt_buffer(self, expert=False):
        buffer = self.agent.offline_buffer if expert else self.agent.online_buffer
        buffer.data["next_next_observation"] = []
        for traj_idx in range(buffer.num_trajs):
            traj = buffer.get_trajectory(traj_idx)
            next_obs = traj['next_observation']
            # create next_next observation from next_observation
            next_next_obs = torch.cat([next_obs[1:], next_obs[-1].unsqueeze(0)], dim=0)
            buffer.data['next_next_observation'].append(next_next_obs)

    def _update_value_policy(self):
        self.q_net.train()
        self.policy_net.train()
        online_dataloader = DataLoader(
            self.agent.online_buffer,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True
        )
        expert_dataloader = DataLoader(
            self.agent.offline_buffer,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True
        )
        for _ in range(self.update_epochs):
            losses = {'value_forward_loss':[], 'value_backward_loss':[], 'v_loss':[], 'bc_loss':[], 'entropy':[]}
            if self.auto_entropy_tuning:
                losses.update({'alpha_loss':[], 'alpha':[]})
            # stops when the shorter dataloader is exhausted
            for agent_batch, expert_batch in zip(online_dataloader, expert_dataloader):
                obs = agent_batch["observation"].to(device).requires_grad_()
                next_obs = agent_batch["next_observation"].to(device).requires_grad_()
                next_next_obs = agent_batch["next_next_observation"].to(device).requires_grad_()
                task_emb = agent_batch["task_embedding"].to(device).requires_grad_()
                exp_obs = expert_batch["observation"].to(device).requires_grad_()
                exp_next_obs = expert_batch["next_observation"].to(device).requires_grad_()
                exp_next_next_obs = expert_batch["next_next_observation"].to(device).requires_grad_()
                exp_task_emb = expert_batch["task_embedding"].to(device).requires_grad_()
                # obs.register_hook(lambda grad: print('obs grad', grad.mean()))
                # exp_obs.register_hook(lambda grad: print('exp obs grad', grad.mean()))
                # compute values
                v_curr = self.q_net(obs, next_obs, task_emb).squeeze()
                v_next = self.q_net(next_obs, next_next_obs, task_emb).squeeze()
                gt_v_curr = self.q_net(exp_obs, exp_next_obs, exp_task_emb).squeeze()
                gt_v_next = self.q_net(exp_next_obs, exp_next_next_obs, exp_task_emb).squeeze()
                # compute targets
                v_curr_target = self.q_target(obs, next_obs, task_emb).squeeze().detach()
                v_next_target = self.q_target(next_obs, next_next_obs, task_emb).squeeze().detach()
                gt_v_curr_target = self.q_target(exp_obs, exp_next_obs, exp_task_emb).squeeze().detach()
                gt_v_next_target = self.q_target(exp_next_obs, exp_next_next_obs, exp_task_emb).squeeze().detach()
                # update value function
                backward_residual = self.gamma * v_next - v_curr_target
                forward_residual = self.gamma * v_next_target - v_curr
                gt_backward_residual = self.gamma * gt_v_next - gt_v_curr_target
                gt_forward_residual = self.gamma * gt_v_next_target - gt_v_curr
                # compute losses
                backward_dual_loss = self.Lambda * self.eta * (self.beta *  self._f_star(gt_backward_residual) \
                                    + (1-self.beta)* self._f_star(backward_residual) \
                                    - (1-self.beta) * backward_residual)
                backward_dual_loss = backward_dual_loss.mean()
                forward_dual_loss = self.Lambda * (self.beta * self._f_star(gt_forward_residual) \
                                    + (1-self.beta)* self._f_star(forward_residual) \
                                    - (1-self.beta) * forward_residual)
                forward_dual_loss = forward_dual_loss.mean()
                # orthogonal update
                forward_grad_dict, backward_grad_dict = {}, {}
                self.q_optimizer.zero_grad(set_to_none=True)
                forward_dual_loss.backward(retain_graph=True)
                for name, param in self.q_net.named_parameters():
                    if param.grad is not None:
                        forward_grad_dict[name] = param.grad.clone().detach().reshape(-1)
                backward_dual_loss.backward(retain_graph=True)
                for name, param in self.q_net.named_parameters():
                    if param.grad is not None:
                        backward_grad_dict[name] = param.grad.clone().detach().reshape(-1) - forward_grad_dict[name]
                # update the gradients with orthogonal projection
                projected_gradients = {}
                for name in forward_grad_dict.keys():
                    forward_grad, backward_grad = forward_grad_dict[name], backward_grad_dict[name]
                    parallel_coef = (torch.dot(forward_grad, backward_grad) / max(torch.dot(forward_grad, forward_grad), 1e-10)).item()
                    # projection option 1
                    # projected_gradients[name] = (1-parallel_coef) * forward_grad + backward_grad
                    # projection option 2
                    projected_gradients[name] = backward_grad - parallel_coef * forward_grad 
                self.q_optimizer.zero_grad(set_to_none=True)
                v_loss = torch.mean((1 - self.Lambda) * v_curr)
                v_loss.backward()
                for name, param in self.q_net.named_parameters():
                    if name in projected_gradients:
                        # projection option 1
                        # param.grad += projected_gradients[name].reshape(param.shape)
                        # projection option 2
                        param.grad += self.Lambda * (forward_grad_dict[name].reshape(param.shape) 
                                                       + self.eta * projected_gradients[name].reshape(param.shape))
                self.q_optimizer.step()
                losses["value_forward_loss"].append(forward_dual_loss.item())
                losses["value_backward_loss"].append(backward_dual_loss.item())
                losses["v_loss"].append(v_loss.item())
                # update policy
                robot_emb = agent_batch["robot_embedding"].to(device).requires_grad_()
                qpos = agent_batch["qpos"].to(device) if "qpos" in agent_batch else None
                qvel = agent_batch["qvel"].to(device) if "qvel" in agent_batch else None
                actions = agent_batch["actions"].to(device)
                robot_action_dim = agent_batch["robot_action_dim"].to(device)
                # robot_emb.register_hook(lambda grad: print('robot emb grad', grad.mean()))
                _, prediction_info = self.policy_net(obs, task_emb, robot_emb,
                                                        action=actions, qpos=qpos, qvel=qvel,
                                                        robot_action_dim=robot_action_dim, return_info=True)
                log_prob = prediction_info['log_prob']
                entropy = prediction_info['entropy'].mean()
                # weighted bc update
                # # bc option 1
                # pi_residual = self.q_net(obs, next_obs, task_emb).detach()
                # pi_residual = (pi_residual - pi_residual.mean()) / (pi_residual.std() + 1e-8)
                # weight = torch.exp(self.temperature * pi_residual)
                # weight = torch.clamp(weight, max= EXP_ADV_MAX)
                # bc_loss = - (weight * log_prob).mean()
                # policy_loss = bc_loss - self.alpha.detach() * entropy
                # bc option 2
                pi_residual = self.gamma * v_next - v_curr
                w_e = self._f_star_prime(pi_residual.detach())
                w_e = torch.max(w_e, torch.zeros_like(w_e))
                bc_loss = - (w_e * log_prob).mean()
                policy_loss = bc_loss - self.alpha.detach() * entropy
                self.policy_optimizer.zero_grad()
                policy_loss.backward()
                pg = torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
                self.policy_optimizer.step()
                losses["bc_loss"].append(bc_loss.item())
                losses["entropy"].append(entropy.item())
                if wandb.run is not None:
                    _log_diag(losses, value_mean=v_curr.mean(), value_std=v_curr.std(),
                              td_mean=pi_residual.mean(), td_std=pi_residual.std(),
                              policy_grad_norm=pg, **_w_stats(w_e))
                # Update temperature parameter (alpha)
                if self.auto_entropy_tuning:
                    alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
                    self.alpha_optimizer.zero_grad()
                    alpha_loss.backward()
                    self.alpha_optimizer.step()
                    self.alpha = self.log_alpha.exp()
                    losses["alpha_loss"].append(alpha_loss.item())
                    losses["alpha"].append(self.alpha.item())
                self._update_target_networks()
            if self.use_lr_scheduler:
                self.q_scheduler.step()
                self.policy_scheduler.step()
            # Log average losses for the epoch
            loss_log = {}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'value_policy/{key}'] = np.mean(losses[key])
            loss_log["value_policy/value_lr"] = self.q_optimizer.param_groups[0]['lr']
            loss_log["value_policy/policy_lr"] = self.policy_optimizer.param_groups[0]['lr']
            wandb.log(loss_log)
        self.policy_net.eval()
        self.q_net.eval()

    def _update_value(self) -> None:
        self.q_net.train()
        online_dataloader = DataLoader(
            self.agent.online_buffer,
            batch_size=self.batch_size,
            shuffle=True,
        )
        expert_dataloader = DataLoader(
            self.agent.offline_buffer,
            batch_size=self.batch_size,
            shuffle=True,
        )
        for _ in range(self.update_epochs):
            losses = {'q_forward_loss':[], 'q_backward_loss':[], 'v_loss':[]}
            # stops when the shorter dataloader is exhausted
            for agent_batch, expert_batch in zip(online_dataloader, expert_dataloader):
                # skip if the batch sizes are different
                if agent_batch["observation"].size(0) != expert_batch["observation"].size(0):
                    continue
                obs = agent_batch["observation"].to(device)
                next_obs = agent_batch["next_observation"].to(device)
                next_next_obs = agent_batch["next_next_observation"].to(device)
                task_emb = agent_batch["task_embedding"].to(device)
                exp_obs = expert_batch["observation"].to(device)
                exp_next_obs = expert_batch["next_observation"].to(device)
                exp_next_next_obs = expert_batch["next_next_observation"].to(device)
                exp_task_emb = expert_batch["task_embedding"].to(device)
                # compute values
                v_curr = self.q_net(obs, next_obs, task_emb)
                v_next = self.q_net(next_obs, next_next_obs, task_emb)
                gt_v_curr = self.q_net(exp_obs, exp_next_obs, exp_task_emb)
                gt_v_next = self.q_net(exp_next_obs, exp_next_next_obs, exp_task_emb)
                # compute targets
                v_curr_target = self.q_target(obs, next_obs, task_emb).detach()
                v_next_target = self.q_target(next_obs, next_next_obs, task_emb).detach()
                gt_v_curr_target = self.q_target(exp_obs, exp_next_obs, exp_task_emb).detach()
                gt_v_next_target = self.q_target(exp_next_obs, exp_next_next_obs, exp_task_emb).detach()
                # update value function
                backward_residual = self.gamma * v_next - v_curr_target
                forward_residual = self.gamma * v_next_target - v_curr
                gt_backward_residual = self.gamma * gt_v_next - gt_v_curr_target
                gt_forward_residual = self.gamma * gt_v_next_target - gt_v_curr
                # compute losses
                backward_dual_loss = self.Lambda * self.eta * (self.beta *  self._f_star(gt_backward_residual) \
                                    + (1-self.beta)* self._f_star(backward_residual) \
                                    - (1-self.beta) * backward_residual)
                backward_dual_loss = backward_dual_loss.mean()
                forward_dual_loss = self.Lambda * (self.beta * self._f_star(gt_forward_residual) \
                                    + (1-self.beta)* self._f_star(forward_residual) \
                                    - (1-self.beta) * forward_residual)
                forward_dual_loss = forward_dual_loss.mean()
                v_loss_val = 0.5 * (backward_dual_loss + forward_dual_loss)
                # orthogonal update
                forward_grad_dict, backward_grad_dict = {}, {}
                self.q_optimizer.zero_grad(set_to_none=True)
                forward_dual_loss.backward(retain_graph=True)
                for name, param in self.q_net.named_parameters():
                    if param.grad is not None:
                        forward_grad_dict[name] = param.grad.clone().detach().reshape(-1)
                backward_dual_loss.backward(retain_graph=True)
                for name, param in self.q_net.named_parameters():
                    if param.grad is not None:
                        backward_grad_dict[name] = param.grad.clone().detach().reshape(-1) - forward_grad_dict[name]
                # update the gradients with orthogonal projection
                projected_gradients = {}
                for name in forward_grad_dict.keys():
                    forward_grad, backward_grad = forward_grad_dict[name], backward_grad_dict[name]
                    parallel_coef = (torch.dot(forward_grad, backward_grad) / max(torch.dot(forward_grad, forward_grad), 1e-10)).item()
                    projected_gradients[name] = backward_grad - parallel_coef * forward_grad 
                    # projected_gradients[name] = (1-parallel_coef) * forward_grad + backward_grad
                self.q_optimizer.zero_grad(set_to_none=True)
                v_loss = torch.mean((1 - self.Lambda) * v_curr)
                v_loss.backward()
                for name, param in self.q_net.named_parameters():
                    if name in projected_gradients:
                        # param.grad += projected_gradients[name].reshape(param.shape)
                        param.grad += self.Lambda * (forward_grad_dict[name].reshape(param.shape) 
                                                       + self.eta * projected_gradients[name].reshape(param.shape))
                self.q_optimizer.step()
                losses["q_forward_loss"].append(forward_dual_loss.item())
                losses["q_backward_loss"].append(backward_dual_loss.item())
                v_loss_val += v_loss.item()
                losses["v_loss"].append(v_loss_val.item())
                self._update_target_networks()
            if self.use_lr_scheduler:
                self.q_scheduler.step()
            # Log average losses for the epoch
            loss_log = {"v_updates": self.v_updates}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'value/{key}'] = np.mean(losses[key])
            loss_log["value/q_lr"] = self.q_optimizer.param_groups[0]['lr']
            wandb.log(loss_log)
            self.v_updates += 1
        self.q_net.eval()
    
    def _update_policy(self) -> None:
        """Update the policy function via weighted behavior cloning.
        """
        self.policy_net.train()
        dataloader = DataLoader(
            self.agent.online_buffer,
            batch_size=self.policy_batch_size,
            shuffle=True,
        )
        for _ in range(self.policy_epochs):
            losses = {'bc_loss':[], 'entropy':[]}
            if self.auto_entropy_tuning:
                losses.update({'alpha_loss':[], 'alpha':[]})
            for batch in dataloader:
                obs = batch["observation"].to(device)
                next_obs = batch["next_observation"].to(device)
                next_next_obs = batch["next_next_observation"].to(device)
                task_emb = batch["task_embedding"].to(device)
                robot_emb = batch["robot_embedding"].to(device)
                qpos = batch["qpos"].to(device) if "qpos" in batch else None
                qvel = batch["qvel"].to(device) if "qvel" in batch else None
                actions = batch["actions"].to(device)
                robot_action_dim = batch["robot_action_dim"].to(device)
                action, prediction_info = self.policy_net(obs, task_emb, robot_emb, 
                                                        action=actions, qpos=qpos, qvel=qvel,
                                                        robot_action_dim=robot_action_dim, return_info=True)
                # Compute loss
                log_prob = prediction_info['log_prob']
                entropy = prediction_info['entropy'].mean()
                with torch.no_grad():
                    V = self.q_target(obs, next_obs, task_emb).detach()
                    V_next = self.q_target(next_obs, next_next_obs, task_emb).detach()
                    pi_residual = self.gamma * V_next - V
                # weight = torch.exp(self.temperature * pi_residual)
                # weight = torch.clamp(weight, max= EXP_ADV_MAX)
                # bc_loss = - (weight * log_prob).mean()
                # policy_loss = bc_loss - self.alpha.detach() * entropy
                w_e = self._f_star_prime(pi_residual.detach())
                w_e = torch.max(w_e, torch.zeros_like(w_e))
                log_prob = prediction_info['log_prob']
                entropy = prediction_info['entropy'].mean()
                bc_loss = - (w_e * log_prob).mean()
                policy_loss = bc_loss - self.alpha.detach() * entropy
                self.policy_optimizer.zero_grad()
                policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
                self.policy_optimizer.step()
                losses["bc_loss"].append(bc_loss.item())
                losses["entropy"].append(entropy.item())
                # Update temperature parameter (alpha)
                if self.auto_entropy_tuning:
                    alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
                    self.alpha_optimizer.zero_grad()
                    alpha_loss.backward()
                    self.alpha_optimizer.step()
                    self.alpha = self.log_alpha.exp()
                    losses["alpha_loss"].append(alpha_loss.item())
                    losses["alpha"].append(self.alpha.item())
            if self.use_lr_scheduler:
                self.policy_scheduler.step()
            # Log average losses for the epoch
            loss_log = {"p_updates": self.p_updates}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'policy/{key}'] = np.mean(losses[key])
            loss_log["policy/policy_lr"] = self.policy_optimizer.param_groups[0]['lr']
            wandb.log(loss_log) 
            self.p_updates += 1
        self.policy_net.eval()


    def _update_target_networks(self, tau=None):
        """Soft update target Q-networks."""
        tau = tau or self.tau
        # Update target networks
        for target_param, param in zip(self.q_target.parameters(), self.q_net.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

    def predict_action(
        self,
        obs: dict,
        info: Any = None,
        actions: Any = None,
        return_info: bool = False,
        deterministic: bool = False,
    ) -> Any:
        """Return an action for a given observation, optionally with extra info."""
        observation = torch.FloatTensor(obs["observation"]).to(device)
        task_embedding = torch.FloatTensor(obs["task_embedding"]).to(device)
        robot_embedding = torch.FloatTensor(obs["robot_embedding"]).to(device)
        qpos = torch.FloatTensor(obs["qpos"]).to(device) if "qpos" in obs else None
        qvel = torch.FloatTensor(obs["qvel"]).to(device) if "qvel" in obs else None
        discrete = False
        if return_info and info is not None:
            robot_action_dim = torch.FloatTensor(info["robot_action_dim"]).to(device)
            if actions is not None:
                if discrete:
                    actions = torch.LongTensor(actions).to(device)
                else:
                    actions = torch.FloatTensor(actions).to(device)
            with torch.no_grad():
                action, prediction_info = self.policy_net(
                    observation,
                    task_embedding,
                    robot_embedding,
                    qpos=qpos,
                    qvel=qvel,
                    discrete=discrete,
                    action=actions,
                    robot_action_dim=robot_action_dim,
                    return_info=True,
                    deterministic=deterministic,
                )
            prediction_info["robot_action_dim"] = robot_action_dim
            # prediction_info["discrete"] = False
            action = action.squeeze(0).cpu().numpy()
            return action, prediction_info
        with torch.no_grad():
            action = self.policy_net(
                observation,
                task_embedding,
                robot_embedding,
                qpos=qpos,
                qvel=qvel,
                discrete=discrete,
                deterministic=deterministic,
            )
        action = action.squeeze(0).cpu().numpy()
        return action