from .d4rl_env import D4RLEnvironment, D4RL_ENVIRONMENTS
from .gym_env import GymEnvironment, GYM_ENVIRONMENTS
from .miracle_env import MiracleEnv, BENCHMARK_TASKS, BENCHMARK_ROBOTS
from .real_world_env import RealWorldEnv

def list_available_gym_envs():
    """List all available Gym environments."""
    return GYM_ENVIRONMENTS.keys()

def list_available_d4rl_envs():
    """List all available D4RL environments."""
    return D4RL_ENVIRONMENTS.keys()

def list_miracle_benchmark_tasks():
    """List all available Miracle benchmark tasks."""
    return BENCHMARK_TASKS

def list_miracle_benchmark_robots():
    """List all available Miracle benchmark robots."""
    return BENCHMARK_ROBOTS
