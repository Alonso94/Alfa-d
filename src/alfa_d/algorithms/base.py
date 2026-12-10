import logging
from pathlib import Path

import yaml
import numpy as np

import torch
import torch.nn as nn

import wandb

from alfa_d.overrides import deep_merge


logger = logging.getLogger("alfa_d")
TRANSFER_PROFILES = {"conservative", "full"}
TRANSFER_CONTRACT = "masked_xy_v1"
TRANSFER_OVERRIDES_DIR = Path("configs/config_overrides/algorithm/transfer")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
class BaseAlgorithm(torch.nn.Module):
    def __init__(self, agent: torch.nn.Module, config_overrides: dict = None):
        """Initialize the benchmark runner.
        Args:
            tasks: List of tasks to benchmark
            robots: List of robot types to benchmark
            seed: Random seed for reproducibility
            algorithm: Algorithm to benchmark
            encoder: Encoder type to use
            use_wandb: Whether to use wandb for logging
            config_overrides: Dictionary of hyperparameter overrides
        """
        super().__init__()
        self.agent = agent
        self._explicit_overrides = config_overrides
        self.agent.register_algorithm(self)
        self.get_num_layers()
        self.setup()
        wandb.config.update(self.config)
        wandb.config.update(self.agent.encoder.config)
        wandb.config.update({
            "tasks": ','.join(self.agent.env.tasks),
            "robots": ','.join(self.agent.env.robots),
        })
        self.apply(self.init_weights)
        self.eval()

        # Populated only after a sim checkpoint is loaded and
        # configure_transfer() is called by the real-world runner.
        self.transfer_active = False
        self.transfer_profile = None
        self.transfer_override_file = None
        self.transfer_overrides = None
        # Warm-start flag (sim curriculum): skip one-time offline pretraining so a
        # loaded checkpoint is not clobbered (honored by LAPO.run()).
        self.skip_pretrain = False

    @property
    def config_overrides(self):
        """Explicit overrides if passed at construction; else agent-resolved."""
        if self._explicit_overrides is not None:
            return self._explicit_overrides
        return getattr(self.agent, "algorithm_overrides", None) or {}

    def load_config(self, config_path: str) -> dict:
        """Load configuration from file and apply overrides."""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return deep_merge(config, self.config_overrides)

    def configure_transfer(self, profile, source_checkpoint):
        """Apply a named, config-driven fine-tuning profile to a sim policy."""
        profile = str(profile).lower()
        if profile not in TRANSFER_PROFILES:
            raise ValueError(
                f"Unknown transfer profile {profile!r}; expected one of "
                f"{sorted(TRANSFER_PROFILES)}"
            )
        self.validate_transfer_source(source_checkpoint)
        overrides, override_file = self._load_transfer_overrides(profile)
        self._apply_transfer_overrides(overrides)
        self.transfer_active = True
        self.transfer_profile = profile
        self.transfer_override_file = str(override_file)
        self.transfer_overrides = overrides
        self._log_transfer_configuration()

    def _load_transfer_overrides(self, profile: str):
        """Load this algorithm's profile from the dedicated transfer scope."""
        path = TRANSFER_OVERRIDES_DIR / f"{self.__class__.__name__.lower()}.yaml"
        if not path.exists():
            raise NotImplementedError(
                f"{self.__class__.__name__} has no transfer override file: {path}"
            )
        with path.open("r", encoding="utf-8") as stream:
            profiles = (yaml.safe_load(stream) or {}).get("profiles", {})
        if profile not in profiles:
            raise ValueError(
                f"Transfer override {path} has no profile {profile!r}; "
                f"available profiles: {sorted(profiles)}"
            )
        return profiles[profile] or {}, path

    def _apply_transfer_overrides(self, overrides: dict) -> None:
        """Apply module, scalar, and optimizer overrides from transfer YAML."""
        for operation in overrides.get("modules", []):
            module_name = operation["name"]
            module = getattr(self, module_name, None)
            if not isinstance(module, nn.Module):
                raise ValueError(
                    f"Unknown transfer module {module_name!r} on "
                    f"{self.__class__.__name__}"
                )
            if operation["trainable"]:
                self._unfreeze_module(module)
            else:
                self._freeze_module(module)

        for name, value in overrides.get("settings", {}).items():
            current = getattr(self, name, None)
            if torch.is_tensor(current) and value is not None:
                value = torch.as_tensor(value, dtype=current.dtype, device=current.device)
            setattr(self, name, value)

        for name, spec in overrides.get("optimizers", {}).items():
            setattr(self, name, self._build_transfer_optimizer(name, spec))

        if overrides.get("optimizers"):
            self._validate_transfer_optimizer_coverage()

    def _build_transfer_optimizer(self, name: str, spec: dict):
        optimizer_type = spec.get("type", "Adam")
        if optimizer_type != "Adam":
            raise ValueError(
                f"Unsupported transfer optimizer {optimizer_type!r} for {name}; "
                "only Adam is currently supported"
            )

        groups = []
        parameter_ids = set()
        for group_spec in spec.get("groups", []):
            parameters = []
            for module_name in group_spec.get("modules", []):
                module = getattr(self, module_name, None)
                if not isinstance(module, nn.Module):
                    raise ValueError(
                        f"Unknown transfer optimizer module {module_name!r} on "
                        f"{self.__class__.__name__}"
                    )
                for parameter in self._trainable_parameters(module):
                    if id(parameter) not in parameter_ids:
                        parameters.append(parameter)
                        parameter_ids.add(id(parameter))
            if not parameters:
                raise ValueError(f"Transfer optimizer {name!r} has an empty parameter group")
            group = {
                key: value for key, value in group_spec.items()
                if key != "modules"
            }
            group["params"] = parameters
            groups.append(group)

        if not groups:
            raise ValueError(f"Transfer optimizer {name!r} has no parameter groups")
        return torch.optim.Adam(
            groups,
            weight_decay=spec.get("weight_decay", self.config.get("weight_decay", 0.0)),
            eps=spec.get("eps", 1e-5),
        )

    def _validate_transfer_optimizer_coverage(self) -> None:
        trainable = {id(parameter) for parameter in self.parameters() if parameter.requires_grad}
        optimized = [
            id(parameter)
            for value in vars(self).values()
            if isinstance(value, torch.optim.Optimizer)
            for group in value.param_groups
            for parameter in group["params"]
        ]
        if len(optimized) != len(set(optimized)) or set(optimized) != trainable:
            raise ValueError(
                "Transfer optimizers must cover every trainable parameter exactly; "
                f"optimizer entries={len(optimized)}, unique optimized={len(set(optimized))}, "
                f"trainable={len(trainable)}"
            )

    def validate_transfer_source(self, source_checkpoint):
        """Validate transfer metadata without freezing or creating optimizers.

        The eval-only hardware gate uses this path so an incompatible or legacy
        checkpoint is rejected while all update configuration remains disabled.
        """
        payload = self._load_transfer_payload(source_checkpoint)
        self._validate_transfer_payload(payload)
        return payload

    def _load_transfer_payload(self, source_checkpoint):
        if isinstance(source_checkpoint, (str, Path)):
            try:
                map_location = next(self.parameters()).device
            except StopIteration:
                map_location = "cpu"
            return torch.load(source_checkpoint, map_location=map_location)
        if not isinstance(source_checkpoint, dict):
            raise TypeError("source_checkpoint must be a checkpoint payload or path")
        return source_checkpoint

    def _validate_transfer_payload(self, payload: dict) -> None:
        expected_algorithm = self.__class__.__name__
        actual_algorithm = payload.get("algorithm_name")
        if actual_algorithm != expected_algorithm:
            raise ValueError(
                f"Transfer algorithm mismatch: checkpoint={actual_algorithm!r}, "
                f"runner={expected_algorithm!r}"
            )

        expected_encoder = self.agent.encoder_type
        actual_encoder = payload.get("encoder_type")
        if actual_encoder != expected_encoder:
            raise ValueError(
                f"Transfer encoder mismatch: checkpoint={actual_encoder!r}, "
                f"runner={expected_encoder!r}"
            )

        actual_action_dim = payload.get("action_dim")
        if actual_action_dim is None or int(actual_action_dim) != int(self.action_dim):
            raise ValueError(
                f"Transfer action-dimension mismatch: checkpoint={actual_action_dim!r}, "
                f"runner={self.action_dim!r}"
            )

        run_metadata = payload.get("run_metadata") or {}
        sim_metadata = run_metadata.get("sim_proxy") or {}
        contract = payload.get("contract") or run_metadata.get("contract") or sim_metadata.get("contract")
        if contract != TRANSFER_CONTRACT:
            raise ValueError(
                f"Transfer contract mismatch: checkpoint={contract!r}, "
                f"required={TRANSFER_CONTRACT!r}"
            )

    @staticmethod
    def _freeze_module(module: nn.Module) -> None:
        module.requires_grad_(False)
        module.eval()

    @staticmethod
    def _unfreeze_module(module: nn.Module) -> None:
        module.requires_grad_(True)

    @staticmethod
    def _trainable_parameters(module: nn.Module):
        return [parameter for parameter in module.parameters() if parameter.requires_grad]

    def _log_transfer_configuration(self) -> None:
        trainable = [name for name, parameter in self.named_parameters() if parameter.requires_grad]
        frozen = [name for name, parameter in self.named_parameters() if not parameter.requires_grad]
        logger.info(
            "Configured %s transfer profile=%s trainable=%d frozen=%d",
            self.__class__.__name__, self.transfer_profile, len(trainable), len(frozen),
        )
        logger.info("Transfer trainable parameters: %s", ", ".join(trainable) or "<none>")
        logger.info("Transfer frozen parameters: %s", ", ".join(frozen) or "<none>")

    def effective_transfer_config(self):
        """Snapshot of the update process actually running after configure_transfer:
        per-optimizer effective learning rates, which top-level modules ended up
        frozen, and the hyperparameters the transfer override rewrote
        (collection size, epochs, clip range, entropy, ...).

        Introspects rather than special-cases each algorithm, so it stays correct
        as transfer override files change. Used by run_sim_proxy.py
        and run_realworld.py to record the update process a checkpoint was tuned
        or fine-tuned under, so a sim-side hyperparameter search can be verified
        to be tuning the same process that runs on hardware.
        """
        if not self.transfer_active:
            return None
        optimizers = {
            name: [{"name": group.get("name"), "lr": group["lr"]} for group in attr.param_groups]
            for name, attr in vars(self).items()
            if isinstance(attr, torch.optim.Optimizer)
        }
        frozen_top_level = sorted({
            name.split(".", 1)[0] for name, parameter in self.named_parameters()
            if not parameter.requires_grad
        })
        hp_keys = list((
            "collection_steps", "rl_batch_size", "policy_batch_size", "value_batch_size",
            "disc_batch_size", "discriminator_batch_size", "transfer_decoder_batch_size",
            "rl_epochs_per_iter", "policy_epochs", "value_epochs", "transfer_decoder_epochs",
            "discriminator_epochs_per_iter", "discriminator_epochs", "discriminator_update_freq",
            "clip_range", "entropy_coef", "max_grad_norm", "use_lr_scheduler", "use_rl_scheduler",
        ))
        for key in (self.transfer_overrides or {}).get("settings", {}):
            if key not in hp_keys:
                hp_keys.append(key)
        hyperparameters = {}
        for key in hp_keys:
            if not hasattr(self, key):
                continue
            value = getattr(self, key)
            if torch.is_tensor(value) and value.numel() == 1:
                value = value.item()
            hyperparameters[key] = value
        return {
            "profile": self.transfer_profile,
            "override_file": self.transfer_override_file,
            "optimizers": optimizers,
            "frozen_top_level_modules": frozen_top_level,
            "hyperparameters": hyperparameters,
        }


    def training_state(self) -> dict:
        """What resuming needs beyond state_dict(): optimizer and LR-scheduler state,
        non-parameter tensors (e.g. SMODICE's log_alpha) and scalar counters."""
        state = {}
        for name, value in vars(self).items():
            if isinstance(value, (torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler)):
                state[name] = value.state_dict()
            elif isinstance(value, torch.Tensor) and not isinstance(value, nn.Parameter):
                state[name] = value.detach().clone()
            elif isinstance(value, (bool, int, float)) and not name.startswith("_"):
                state[name] = value
        return state

    def load_training_state(self, state: dict) -> None:
        for name, value in state.items():
            current = getattr(self, name, None)
            if isinstance(current, (torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler)):
                current.load_state_dict(value)
            elif isinstance(current, torch.Tensor):
                # In place: an optimizer may hold this exact tensor (log_alpha).
                current.data.copy_(value.to(current.device))
            else:
                setattr(self, name, value)

    def init_weights(self, module: nn.Module):
        """Initialize weights of the networks using Orthogonal initialization."""
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
    
    def get_num_layers(self):
        """Get the number of layers in the encoder."""
        with open("configs/algorithm/base.yaml", 'r', encoding='utf-8') as f:
            base_protocol = yaml.safe_load(f)
        self.num_layers = base_protocol["num_layers"]['mode_multipliers'][self.agent.mode]

    def setup(self):
        """Setup the agent. This method should be overridden by subclasses."""
        raise NotImplementedError("Subclasses should implement this method.")
    
    def run(self):
        """Train the agent. This method should be overridden by subclasses."""
        raise NotImplementedError("Subclasses should implement this method.")

    def predict_action(self, obs, info, return_info=False):
        """Predict action from the agent. This method should be overridden by subclasses."""
        raise NotImplementedError("Subclasses should implement this method.")
