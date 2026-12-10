import numpy as np


class MazeRewardCalculator:
    """Potential-based reward shaping for D4RL maze envs.

    Replaces gymnasium-robotics' ``exp(-distance)`` dense reward with the PBRS
    template used by MIRACLE: ``progress = gamma * phi(s') - phi(s)`` plus a
    success bonus and a step cost, clipped to ``[-CLIP, CLIP]``. PBRS preserves
    the optimal policy of the underlying MDP while providing a constant
    gradient signal regardless of distance to the goal, which the native
    ``exp(-d)`` shape does not (its gradient decays exponentially in ``d``).
    """

    REWARD_GAMMA = 0.99
    PROGRESS_SCALE = 5.0
    FIRST_SUCCESS_BONUS = 2.0
    SUSTAINED_SUCCESS_BONUS = 0.05
    STEP_COST = 0.005
    CLIP_REWARD = 10.0
    MAX_DISTANCE = 8.0  # UMaze diagonal in scaled coords (both pointmaze x4 and antmaze)

    def __init__(self):
        self.prev_potential = 0.0
        self.was_successful = False

    @classmethod
    def potential(cls, achieved_goal, desired_goal):
        distance = float(np.linalg.norm(np.asarray(achieved_goal) - np.asarray(desired_goal)))
        return float(np.clip(1.0 - distance / cls.MAX_DISTANCE, 0.0, 1.0))

    def reset(self, achieved_goal, desired_goal, success):
        self.prev_potential = self.potential(achieved_goal, desired_goal)
        self.was_successful = bool(success)

    def step(self, achieved_goal, desired_goal, success):
        phi_next = self.potential(achieved_goal, desired_goal)
        first_success = bool(success and not self.was_successful)
        reward_progress = self.PROGRESS_SCALE * (self.REWARD_GAMMA * phi_next - self.prev_potential)
        reward_success = (self.FIRST_SUCCESS_BONUS * float(first_success)
                          + self.SUSTAINED_SUCCESS_BONUS * float(success))
        reward_step = -self.STEP_COST * (1.0 - float(success))
        reward_total = float(np.clip(reward_progress + reward_success + reward_step,
                                     -self.CLIP_REWARD, self.CLIP_REWARD))
        self.prev_potential = phi_next
        self.was_successful = bool(success)
        diagnostics = {
            'reward_progress': float(reward_progress),
            'reward_success': float(reward_success),
            'reward_step_cost': float(reward_step),
            'reward_potential': phi_next,
            'reward_total': reward_total,
        }
        return reward_total, diagnostics
