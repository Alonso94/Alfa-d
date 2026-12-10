"""ODICE adaptation for observation‑only imitation learning (Alfa‑d).

This algorithm adapts the ideas from SMODICE to incorporate the orthogonal
update rule from ODICE.  The agent trains a discriminator to derive
pseudo‑rewards, a value function to estimate returns, and a policy via
weighted behavioural cloning.  Unlike SMODICE, the value and policy
networks share a common encoder, enabling the orthogonal projection of
policy gradients onto the subspace orthogonal to the value gradients.  This
projection mitigates interference between the value and policy updates,
mirroring the orthogonal update rule used in ODICE.  The resulting class
can be selected via the key ``ODICEAdapt`` in Alfa‑d's algorithm registry.
"""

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
from .model import Discriminator, TwinValueNetwork, PolicyNetwork
from alfa_d.data import CombinedTrajBuffer

# Determine computation device once at module load time
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    
class OSMODICE(BaseAlgorithm):
    """Offline imitation learning with orthogonal update rule (adaptation).

    This implementation follows the structure of SMODICE but introduces an
    orthogonal gradient projection when updating the shared encoder of the
    value and policy networks.  By sharing the encoder between value and
    policy, gradients from the value regression serve as the forward (or
    critic) gradients, and gradients from the weighted behavioural cloning
    objective serve as the policy gradients.  Before applying the update, the
    policy gradient is projected onto the orthogonal complement of the
    forward gradient.  The combined gradient is then used to update the
    shared encoder, while the remaining network parameters are updated via
    their respective optimizers.
    """
    def setup(self) -> None:
        """Initialize networks, optimizers and training hyper‑parameters."""
        # Load algorithm configuration
        self.config = self.load_config("configs/algorithm/osmodice.yaml")
        # Build discriminator network; this network uses its own copy of the
        # encoder so that discriminator updates do not interfere with the
        # policy/value encoders.
        self.disc_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.discriminator = Discriminator(
            encoder=self.disc_encoder,
            hidden_dims=self.config["network"]["discriminator_hidden_dims"] * self.num_layers,
        ).to(device)
        # Value network uses a separate copy of the encoder to prevent
        # interference between policy and value gradients.  The hidden dimension
        # list is multiplied by ``num_layers`` as defined in BaseAlgorithm.
        self.value_encoder = copy.deepcopy(self.agent.encoder).to(device)
        self.value_net = TwinValueNetwork(
            encoder=self.value_encoder,
            hidden_dims=self.config["network"]["value_hidden_dims"] * self.num_layers,
            activation=self.config["network"]["activation"],
        ).to(device)
        # add the target network
        self.value_target = copy.deepcopy(self.value_net).to(device)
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
        self.disc_optimizer = optim.Adam(
            self.discriminator.parameters(),
            lr=self.config["discriminator_lr"],
            weight_decay=wd,
            eps=1e-5,
        )
        self.value_optimizer = optim.Adam(
            self.value_net.parameters(),
            lr=self.config["value_lr"],
            weight_decay=wd,
            eps=1e-5,
        )
        self.policy_optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=self.config["policy_lr"],
            weight_decay=wd,
            eps=1e-5,
        )
        # Optional cosine learning rate schedulers for long training runs.  If
        # enabled in the config, schedulers are created for each optimizer.
        self.use_lr_scheduler = self.config.get("use_lr_scheduler", False)
        if self.use_lr_scheduler:
            # The total number of iterations can be estimated from the
            # interaction budget and collection steps.  Schedulers use the
            # number of epochs per iteration to compute their cycle length.
            total_iters = max(1, self.agent.interaction_budget // self.config["collection_steps"])
            disc_total = total_iters * self.config["discriminator_epochs"]
            value_total = total_iters * self.config["value_epochs"]
            policy_total = total_iters * self.config["policy_epochs"]
            self.disc_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.disc_optimizer, T_max=max(1, disc_total), eta_min=1e-5
            )
            self.value_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.value_optimizer, T_max=max(1, value_total), eta_min=1e-5
            )
            self.policy_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.policy_optimizer, T_max=max(1, policy_total), eta_min=1e-5
            )
        # Loss functions
        self.disc_loss_fn = nn.BCEWithLogitsLoss()
        # Hyperparameters controlling update frequencies and scaling factors
        self.collection_steps = self.config["collection_steps"]
        self.discriminator_epochs = self.config["discriminator_epochs"]
        self.discriminator_batch_size = self.config["discriminator_batch_size"]
        self.value_epochs = self.config["value_epochs"]
        self.value_batch_size = self.config["value_batch_size"]
        self.policy_epochs = self.config["policy_epochs"]
        self.policy_batch_size = self.config["policy_batch_size"]
        self.gamma = self.config["gamma"]
        self.max_grad_norm = self.config["max_grad_norm"]
        self.joint_update = self.config["joint_update"]
        # ODICE specific hyper-parameters
        self.Lambda = self.config["lambda"]
        self.eta = self.config["eta"]
        self.tau = self.config["tau"]
        # Define metrics for wandb logging.  Each metric is associated with
        # a step counter; these counters are incremented at the end of each
        # training epoch.
        wandb.define_metric("discriminator/*", step_metric="d_epoch")
        wandb.define_metric("value/*", step_metric="v_updates")
        wandb.define_metric("policy/*", step_metric="p_updates")
        wandb.define_metric("value_policy/*", step_metric="vp_updates")
        self.disc_epoch = 1
        self.v_updates = 1
        self.p_updates = 1
        self.vp_updates = 1
        # f-divergence functions
        self._f = self.config.get("f", "chi")  # Default to chi-squared divergence
        if self._f == 'chi':
            self._f_fn = lambda x: 0.5 * (x - 1) ** 2
            self._f_star_prime = lambda x: torch.relu(x + 1)
            self._f_star = lambda x: 0.5 * x ** 2 + x 
        elif self._f == 'kl':
            self._f_fn = lambda x: x * torch.log(x + 1e-10)
            self._f_star = lambda x: torch.exp(x - 1)
            self._f_star_prime = lambda x: torch.exp(x - 1)
        # Entropy parameters
        self.auto_entropy_tuning = self.config["auto_entropy_tuning"]
        if self.auto_entropy_tuning:
            # Set target entropy to -action_dim as in the original SAC paper
            self.target_entropy = self.config["target_entropy"]
            if self.target_entropy is None:
                self.target_entropy = -self.action_dim
        self.alpha = self.config["alpha"]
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
        """Main training loop for the OSMODICE agent.

        The agent alternates between collecting data, computing pseudo‑rewards, 
        and performing updates of the value and policy networks.
        Training stops when the underlying agent exhausts its interaction budget.
        """
        print("Training OSMODICE Agent...")
        i = 1
        while self.agent.interaction_steps < self.agent.interaction_budget:
            self.agent.interact(self.collection_steps)
            self._update_discriminator()
            self._label_transitions()
            if self.joint_update:
                self._update_value_policy()
            else:
                self._update_value()
                self._update_policy()
            i += 1

    def _update_discriminator(self) -> None:
        """Update the discriminator network using expert and agent observations."""
        self.discriminator.train()
        combined_data = CombinedTrajBuffer(self.agent.online_buffer, self.agent.offline_buffer,
                                           agent_label=0, expert_label=1)
        dataloader = DataLoader(combined_data, batch_size=self.discriminator_batch_size,
                                sampler=combined_data.sampler)
        for epoch in range(self.discriminator_epochs):
            losses = {'bce_loss':[], 'progress_loss':[]}
            for batch in dataloader:
                obs = batch['observation'].requires_grad_().to(device)
                task_emb = batch['task_embedding'].requires_grad_().to(device)
                labels = batch['label'].to(device).float()
                logits, progress = self.discriminator(obs, task_emb)
                bce_loss = self.disc_loss_fn(logits.squeeze(), labels)
                loss = bce_loss
                self.disc_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.max_grad_norm)
                self.disc_optimizer.step()
                losses["bce_loss"].append(loss.item())
            if self.use_lr_scheduler:
                self.disc_scheduler.step()
            # Log average losses for the epoch
            loss_log = {"d_epoch": self.disc_epoch}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'discriminator/{key}'] = np.mean(losses[key])
            loss_log["discriminator/lr"] = self.disc_optimizer.param_groups[0]['lr']
            wandb.log(loss_log)
            self.disc_epoch += 1
        self.discriminator.eval()

    def _label_transitions(self) -> None:
        """Compute pseudo‑rewards for each trajectory in the online buffer.
        """
        self.agent.online_buffer.data['d_rewards'] = []
        self.agent.online_buffer.data['initial_observation'] = []
        for traj_idx in range(self.agent.online_buffer.num_trajs):
            traj = self.agent.online_buffer.get_trajectory(traj_idx)
            obs = traj['observation'].to(device)
            task_emb = traj['task_embedding'].to(device)
            with torch.no_grad():
                logits, progress = self.discriminator(obs, task_emb)
            logits = F.sigmoid(logits).squeeze(-1)
            reward = - torch.log(1-logits + 1e-9) 
            # reward = torch.log(logits + 1e-9) + torch.log(1 - logits + 1e-9)
            self.agent.online_buffer.data['d_rewards'].append(reward.detach())
            # repeat the initial observation to all time steps (rank-agnostic)
            initial_obs = obs[0:1].repeat(obs.size(0), *([1] * (obs.dim() - 1)))
            self.agent.online_buffer.data['initial_observation'].append(initial_obs)

    def _update_value_policy(self):
        self.value_net.train()
        self.policy_net.train()
        dataloader = DataLoader(
            self.agent.online_buffer,
            batch_size=self.value_batch_size,
            shuffle=True,
        )
        for _ in range(self.value_epochs):
            losses = {'value_forward_loss':[],'value_backward_loss':[], "v_loss":[], 'bc_loss':[], 'entropy':[]}
            if self.auto_entropy_tuning:
                losses.update({'alpha_loss':[], 'alpha':[]})
            for batch in dataloader:
                obs = batch["observation"].to(device)
                next_obs = batch["next_observation"].to(device)
                task_emb = batch["task_embedding"].to(device)
                rewards = batch["d_rewards"].to(device)
                # Orthogonal gradient update
                v = self.value_net(obs, task_emb).squeeze()
                v_next = self.value_net(next_obs, task_emb).squeeze()
                with torch.no_grad():
                    target_v = self.value_target(obs, task_emb).squeeze()
                    target_v_next = self.value_target(next_obs, task_emb).squeeze()
                forward_residual = rewards + self.gamma * target_v_next - v
                backward_residual = rewards + self.gamma * v_next - target_v
                forward_dual_loss = torch.mean(self._f_star(forward_residual))
                backward_dual_loss = torch.mean(self._f_star(backward_residual))
                # pi_residual = forward_residual.clone().detach()
                # td_mean, td_min, td_max = torch.mean(forward_residual), torch.min(forward_residual), torch.max(forward_residual)
                self.value_optimizer.zero_grad(set_to_none=True)
                # collected forward and backward grads
                forward_grad_dict, backward_grad_dict = {}, {}
                forward_dual_loss.backward(retain_graph=True)
                for name, param in self.value_net.named_parameters():
                    if param.grad is not None:
                        forward_grad_dict[name] = param.grad.clone().detach().reshape(-1)
                backward_dual_loss.backward(retain_graph=True)
                for name, param in self.value_net.named_parameters():
                    if param.grad is not None:
                        backward_grad_dict[name] = param.grad.clone().detach().reshape(-1) - forward_grad_dict[name]
                # update the gradients with orthogonal projection
                projected_gradients = {}
                for name in forward_grad_dict.keys():
                    forward_grad, backward_grad = forward_grad_dict[name], backward_grad_dict[name]
                    parallel_coef = (torch.dot(forward_grad, backward_grad) / max(torch.dot(forward_grad, forward_grad), 1e-10)).item()
                    projected_gradients[name] = backward_grad - parallel_coef * forward_grad 
                self.value_optimizer.zero_grad(set_to_none=True)
                v_loss = torch.mean((1 - self.Lambda) * v)
                v_loss.backward()
                for name, param in self.value_net.named_parameters():
                    if name in projected_gradients:
                        # param.grad += projected_gradients[name].reshape(param.shape)
                        param.grad += self.Lambda * (forward_grad_dict[name].reshape(param.shape) 
                                                       + self.eta * projected_gradients[name].reshape(param.shape))
                self.value_optimizer.step()
                losses["value_forward_loss"].append(forward_dual_loss.item())
                losses["value_backward_loss"].append(backward_dual_loss.item())
                losses["v_loss"].append(v_loss.item())
                # Update target V network
                self._update_target_networks()
                # policy loss
                robot_emb = batch["robot_embedding"].to(device)
                qpos = batch["qpos"].to(device) if "qpos" in batch else None
                qvel = batch["qvel"].to(device) if "qvel" in batch else None
                actions = batch["actions"].to(device)
                robot_action_dim = batch["robot_action_dim"].to(device)
                _, prediction_info = self.policy_net(obs, task_emb, robot_emb, 
                                                        action=actions, qpos=qpos, qvel=qvel,
                                                        robot_action_dim=robot_action_dim, return_info=True)
                pi_residual = rewards + self.gamma * v_next - v
                w_e = self._f_star_prime(pi_residual.detach())
                w_e = torch.max(w_e, torch.zeros_like(w_e))
                log_prob = prediction_info['log_prob']
                entropy = prediction_info['entropy'].mean()
                bc_loss = - (w_e * log_prob).mean()
                policy_loss = bc_loss - self.alpha.detach() * entropy
                self.policy_optimizer.zero_grad()
                policy_loss.backward()
                pg = torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
                self.policy_optimizer.step()
                losses["bc_loss"].append(bc_loss.item())
                losses["entropy"].append(entropy.item())
                if wandb.run is not None:
                    _log_diag(losses, value_mean=v.mean(), value_std=v.std(),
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
            if self.use_lr_scheduler:
                self.policy_scheduler.step()
            if self.use_lr_scheduler:
                self.value_scheduler.step()
            # Log average losses for the epoch
            loss_log = {"vp_updates": self.vp_updates}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'value_policy/{key}'] = np.mean(losses[key])
            loss_log["value_policy/value_lr"] = self.value_optimizer.param_groups[0]['lr']
            loss_log["value_policy/policy_lr"] = self.policy_optimizer.param_groups[0]['lr']
            wandb.log(loss_log)
            self.vp_updates += 1
        self.value_net.eval()
        self.policy_net.eval()
    
    def _update_value(self) -> None:
        """Update the value function via regression to returns.

        A smooth L1 loss is used to regress the predicted values towards the
        estimated returns.  The value network parameters, including the
        encoder, are updated via standard gradient descent.  Learning rates
        and schedulers are configured in ``setup``.
        """
        self.value_net.train()
        dataloader = DataLoader(
            self.agent.online_buffer,
            batch_size=self.value_batch_size,
            shuffle=True,
        )
        for _ in range(self.value_epochs):
            losses = {'value_forward_loss':[], 'value_backward_loss':[]}
            for batch in dataloader:
                obs = batch["observation"].to(device)
                next_obs = batch["next_observation"].to(device)
                task_emb = batch["task_embedding"].to(device)
                rewards = batch["d_rewards"].to(device)
                # Orthogonal gradient update
                v = self.value_net(obs, task_emb).squeeze()
                v_next = self.value_net(next_obs, task_emb).squeeze()
                target_v = self.value_target(obs, task_emb).squeeze()
                target_v_next = self.value_target(next_obs, task_emb).squeeze()
                forward_residual = rewards + self.gamma * target_v_next - v
                backward_residual = rewards + self.gamma * v_next - target_v
                forward_dual_loss = torch.mean(self._f_star(forward_residual))
                backward_dual_loss = torch.mean(self._f_star(backward_residual))
                # pi_residual = forward_residual.clone().detach()
                # td_mean, td_min, td_max = torch.mean(forward_residual), torch.min(forward_residual), torch.max(forward_residual)
                self.value_optimizer.zero_grad(set_to_none=True)
                # collected forward and backward grads
                forward_grad_dict, backward_grad_dict = {}, {}
                forward_dual_loss.backward(retain_graph=True)
                for name, param in self.value_net.named_parameters():
                    if param.grad is not None:
                        forward_grad_dict[name] = param.grad.clone().detach().reshape(-1)
                backward_dual_loss.backward(retain_graph=True)
                for name, param in self.value_net.named_parameters():
                    if param.grad is not None:
                        backward_grad_dict[name] = param.grad.clone().detach().reshape(-1) - forward_grad_dict[name]
                # update the gradients with orthogonal projection
                projected_gradients = {}
                for name in forward_grad_dict.keys():
                    forward_grad, backward_grad = forward_grad_dict[name], backward_grad_dict[name]
                    parallel_coef = (torch.dot(forward_grad, backward_grad) / max(torch.dot(forward_grad, forward_grad), 1e-10)).item()
                    projected_gradients[name] = backward_grad - parallel_coef * forward_grad 
                self.value_optimizer.zero_grad(set_to_none=True)
                torch.mean((1 - self.Lambda) * v).backward()
                for name, param in self.value_net.named_parameters():
                    if name in projected_gradients:
                        # param.grad += projected_gradients[name].reshape(param.shape)
                        param.grad += self.Lambda * (forward_grad_dict[name].reshape(param.shape) 
                                                       + self.eta * projected_gradients[name].reshape(param.shape))
                self.value_optimizer.step()
                losses["value_forward_loss"].append(forward_dual_loss.item())
                losses["value_backward_loss"].append(backward_dual_loss.item())
                self._update_target_networks()
            if self.use_lr_scheduler:
                self.value_scheduler.step()
            # Log average losses for the epoch
            loss_log = {"v_updates": self.v_updates}
            for key in losses:
                if len(losses[key]) > 0:  # Check if list is not empty
                    loss_log[f'value/{key}'] = np.mean(losses[key])
            loss_log["value/value_lr"] = self.value_optimizer.param_groups[0]['lr']
            wandb.log(loss_log)
            self.v_updates += 1
        self.value_net.eval()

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
                task_emb = batch["task_embedding"].to(device)
                rewards = batch["d_rewards"].to(device)
                robot_emb = batch["robot_embedding"].to(device)
                qpos = batch["qpos"].to(device) if "qpos" in batch else None
                qvel = batch["qvel"].to(device) if "qvel" in batch else None
                actions = batch["actions"].to(device)
                robot_action_dim = batch["robot_action_dim"].to(device)
                action, prediction_info = self.policy_net(obs, task_emb, robot_emb, 
                                                        action=actions, qpos=qpos, qvel=qvel,
                                                        robot_action_dim=robot_action_dim, return_info=True)
                # Compute loss
                # Compute td error
                # R(s) + γT V (s, a) − V (s)
                with torch.no_grad():
                    values = self.value_net(obs, task_emb).squeeze()
                    next_values = self.value_net(next_obs, task_emb).squeeze()
                    td_error = rewards + self.gamma * next_values - values
                # compute the weighted importance
                w_e = self._f_star_prime(td_error.detach()) + 1e-6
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
        # Update target Q1
        for target_param, param in zip(self.value_target.parameters(), self.value_net.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

    def predict_action(
        self,
        obs: dict,
        info: Any = None,
        actions: Any = None,
        return_info: bool = False,
        deterministic: bool = False,
    ) -> Any:
        """Return an action for a given observation.

        This method mirrors the interface in GAIFO so that SMODICE can be
        seamlessly substituted for other algorithms in the Alfa‑d codebase.
        When ``return_info`` is True, auxiliary information such as the
        predicted value and action log‑probability is returned alongside the
        action.
        """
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
                value = self.value_net(observation, task_embedding)
            prediction_info["value"] = value.squeeze()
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