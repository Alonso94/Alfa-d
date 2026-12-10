from .base import BaseAgent
from alfa_d.envs.gym_env import GymEnvironment

class GymAgent(BaseAgent):
    """Gym Agent for Gym environments."""
    def __init__(self, **kwargs):
        self.type = "gym"
        self.mode = 'single'
        self.encoder_type = kwargs.pop("encoder", "direct_conditioning")
        super().__init__(**kwargs)

    def _create_env(self, **kwargs) -> None:
        return GymEnvironment(use_wandb=self.use_wandb, **kwargs)
