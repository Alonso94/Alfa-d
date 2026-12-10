import torch
from alfa_d.encoders import ENCODERS
from .base import BaseAgent
from alfa_d.envs.miracle_env import MiracleEnv
import wandb

device = "cuda" if torch.cuda.is_available() else "cpu"

class MiracleAgent(BaseAgent):
    """Miracle Agent for Miracle environments."""
    def __init__(self, **kwargs):
        self.type = 'miracle'
        self.mode = kwargs.get('mode', 'single')
        self.encoder_type = kwargs.get('encoder', 'attention_conditioning')
        super().__init__(**kwargs)

    def _create_env(self, **kwargs) -> None:
        return MiracleEnv(rotation_representation = 'quaternion', **kwargs)