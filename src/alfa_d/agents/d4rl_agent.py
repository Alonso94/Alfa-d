from .base import BaseAgent
from alfa_d.envs.d4rl_env import D4RLEnvironment

class D4RLAgent(BaseAgent):
    """D4RL Agent for D4RL environments."""
    def __init__(self, **kwargs):
        self.type = "d4rl"
        self.mode = 'single'
        self.encoder_type = kwargs.pop("encoder", "attention_conditioning")
        super().__init__(**kwargs)

    def _create_env(self, **kwargs) -> None:
        return D4RLEnvironment(**kwargs)