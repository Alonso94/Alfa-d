"""Model components for the SMODICE and ODICE algorithms.

This module defines the neural network architectures used by the
SMODICE and ODICE adaptation algorithms.  The code is adapted from
the GAIFO implementation in the original Alfa‑d repository.  It
provides a simple multi‑layer perceptron (MLP) builder along with
three main network classes:

* ``Discriminator`` – distinguishes between expert and agent states.  It
  outputs a binary classification logit as well as a progress term
  bounded in ``[0, 1]``.
* ``ValueNetwork`` – estimates the state value using a learned MLP.
* ``PolicyNetwork`` – outputs a mean action (and optionally log
  probability and entropy) for continuous action spaces.  It
  implements a Gaussian policy and supports both sampling and
  log‑probability computation.  Discrete actions are also supported
  through a simple categorical distribution when ``discrete=True``.

The networks expect an ``encoder`` object to be provided on
construction.  This encoder must implement a forward method with
signature ``encoder(obs, task_emb, robot_emb=None, qpos=None, qvel=None)``
and expose a ``state_dim`` attribute specifying the dimensionality of
the output state embedding.  These requirements mirror those of the
encoders used throughout the Alfa‑d codebase.

"""

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_mlp(input_dim: int, output_dim: int, hidden_dims: List[int], activation: str = "relu") -> nn.Sequential:
    """Construct a simple feed‑forward MLP.

    Parameters
    ----------
    input_dim: int
        Size of the input layer.
    output_dim: int
        Size of the output layer.
    hidden_dims: list of int
        Hidden layer sizes.  Each entry creates one hidden layer.
    activation: str, optional
        Activation function to use: one of ``"relu"``, ``"tanh"`` or
        ``"leaky_relu"``.  Defaults to ``"relu"``.

    Returns
    -------
    nn.Sequential
        A sequential container implementing the MLP.
    """
    layers: List[nn.Module] = []
    # Select activation function
    if activation == "relu":
        act_fn = nn.ReLU
    elif activation == "tanh":
        act_fn = nn.Tanh
    elif activation == "leaky_relu":
        act_fn = lambda: nn.LeakyReLU(0.2)
    else:
        act_fn = nn.ReLU
    dims = [input_dim] + hidden_dims
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        layers.append(act_fn())
    layers.append(nn.Linear(dims[-1], output_dim))
    return nn.Sequential(*layers)


class Discriminator(nn.Module):
    """Discriminator network to distinguish expert vs agent states."""
    def __init__(self, encoder, hidden_dims: List[int], use_spectral_norm: bool = False):
        super().__init__()
        self.encoder = encoder
        self.state_dim = encoder.state_dim
        layers = []
        dims = [self.state_dim] + hidden_dims
        for i in range(len(dims) - 1):
            linear = nn.Linear(dims[i], dims[i+1])
            if use_spectral_norm:
                linear = nn.utils.spectral_norm(linear)
            layers.append(linear)
            layers.append(nn.ReLU())
        # Output layer (single logit)
        out_lin = nn.Linear(dims[-1], 2)
        if use_spectral_norm:
            out_lin = nn.utils.spectral_norm(out_lin)
        layers.append(out_lin)
        self.model = nn.Sequential(*layers)
        self.eval()

    def forward(self, obs: torch.Tensor, task_emb:torch.Tensor) -> torch.Tensor:
        state = self.encoder(obs, task_emb)
        model_output = self.model(state)
        logits, progress = model_output[:, 0], model_output[:, 1]
        progress = F.sigmoid(progress)  # Ensure progress is in [0, 1]
        return logits, progress

class ValueNetwork(nn.Module):
    """Value function network for state value estimation."""

    def __init__(self, encoder: nn.Module, hidden_dims: List[int], activation: str = "relu") -> None:
        super().__init__()
        self.encoder = encoder
        self.state_dim = getattr(encoder, "state_dim")
        self.v_net = build_mlp(self.state_dim, 1, hidden_dims, activation)

    def forward(self, obs: torch.Tensor, task_emb: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """Estimate the value of a given observation and task embedding.

        Additional keyword arguments are forwarded to the encoder to allow
        for optional proprioceptive inputs (e.g. robot joints).  The
        returned tensor has shape [batch_size, 1].
        """
        state = self.encoder(obs, task_emb, *args, **kwargs)
        return self.v_net(state)


class PolicyNetwork(nn.Module):
    """Gaussian (or categorical) policy network for continuous or discrete actions.

    This network produces a mean action given a latent state and supports
    computing log probabilities, entropies and sampling actions.  It
    expects the underlying encoder to handle any necessary observation
    preprocessing (e.g. concatenating task embeddings, robot embeddings
    and proprioceptive inputs).

    Parameters
    ----------
    encoder: nn.Module
        Shared encoder mapping observations to latent states.  Must have
        ``state_dim`` attribute.
    action_dim: int
        Dimensionality of the action space.  For continuous actions this is
        the dimension of the Gaussian mean; for discrete actions it is the
        number of discrete actions.
    hidden_dims: list[int]
        Hidden layer sizes for the policy MLP.
    activation: str, optional
        Activation function to use in the policy MLP.  Defaults to
        ``"relu"``.
    init_log_std: float, optional
        Initial value for the log standard deviation of the Gaussian
        distribution.  Only relevant for continuous action spaces.  The
        parameter is learned during training.
    beta: float, optional
        Scaling factor for discrete action logits.  Ignored for
        continuous actions.
    """

    def __init__(
        self,
        encoder: nn.Module,
        action_dim: int,
        hidden_dims: List[int],
        activation: str = "relu",
        init_log_std: float = -0.5,
        beta: float = 1.0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.state_dim = getattr(encoder, "state_dim")
        # MLP to produce mean (and logits in discrete case)
        self.network = build_mlp(self.state_dim, action_dim, hidden_dims, activation)
        # Learnable log standard deviation for continuous actions
        self.log_std = nn.Parameter(torch.ones((action_dim)) * init_log_std)
        # Clip range for log standard deviation to prevent extreme values
        self.log_std_min: float = -5.0
        self.log_std_max: float = 2.0
        # Scaling factor used when actions are discrete
        self.beta: float = beta

    def _compute_entropy(self, robot_action_dim: torch.Tensor | None = None) -> torch.Tensor:
        """Compute the (per‑sample) entropy of the Gaussian policy.

        If ``robot_action_dim`` is provided, only the first ``k`` dimensions
        contribute to the entropy; remaining dimensions are masked out.  This
        is useful in environments where action dimensions correspond to
        different robots or effectors and not all are active at once.  The
        returned entropy is normalised by the number of active dimensions.
        """
        log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max)
        if robot_action_dim is not None:
            k = robot_action_dim
            # Create a mask for active dimensions: shape [batch_size, action_dim]
            mask = torch.arange(log_std.size(0), device=log_std.device) < k.unsqueeze(1)
            log_std = log_std.masked_fill(~mask, 0)
        else:
            k = self.log_std.size(0)
        # Closed form entropy for a multivariate normal distribution
        term1 = 0.5 * k * np.log(2 * np.pi * np.e)
        term2 = log_std.sum(dim=-1)
        return (term1 + term2) / k

    # Provide a public entropy method for backward compatibility.  This
    # mirrors the interface used in GAIFO's PolicyNetwork, allowing
    # callers to invoke ``entropy(robot_action_dim)`` directly.
    def entropy(self, robot_action_dim: torch.Tensor | None = None) -> torch.Tensor:
        return self._compute_entropy(robot_action_dim)

    def forward(
        self,
        obs: torch.Tensor,
        task_emb: torch.Tensor | None = None,
        robot_emb: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
        qpos: torch.Tensor | None = None,
        qvel: torch.Tensor | None = None,
        robot_action_dim: torch.Tensor | None = None,
        discrete: bool = False,
        return_info: bool = False,
        deterministic: bool = False,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """Compute an action, optionally returning log‑probabilities and entropy.

        The forward method supports both continuous and discrete actions.
        For continuous actions, it returns a Gaussian sample (or provided
        action) along with log‑probabilities and entropies when
        ``return_info`` is True.  For discrete actions, a categorical
        distribution is used.  Additional arguments and keyword arguments
        are forwarded to the encoder.
        """
        # Obtain latent state from encoder.  Pass through any extra args.
        state = self.encoder(obs, task_emb, robot_emb, qpos=qpos, qvel=qvel, *args, **kwargs)
        network_output = self.network(state)
        # Continuous action space via diagonal Gaussian
        mean = network_output  # shape [batch_size, action_dim]
        log_std = torch.clamp(self.log_std, min=self.log_std_min, max=self.log_std_max)
        std = torch.exp(log_std)
        normal = torch.distributions.Normal(mean, std)
        if action is None:
            # Sample a continuous action if none provided
            action = mean.detach() if deterministic else normal.sample().detach()
        if return_info:
            # Compute log probability of provided action
            log_prob = normal.log_prob(action)
            if robot_action_dim is not None:
                mask = torch.arange(action.size(1), device=action.device) < robot_action_dim.unsqueeze(1)
                log_prob = log_prob.masked_fill(~mask, 0)
            log_prob = log_prob.sum(dim=1)
            entropy = self._compute_entropy(robot_action_dim)
            return action, {
                "log_prob": log_prob, "entropy": entropy,
                "mean": mean, "std": std,
            }
        return action
