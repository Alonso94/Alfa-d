from .ppo.main import PPO
from .labco.main import LABCO
from .gaifo.main import GAIFO
from .difo.main import DIFO
from .lapo.main_ppo import LAPO
from .iqlearn.main import IQLearn
from .lsiq.main import LSIQ
from .smodice.main import SMODICE
from .osmodice.main import OSMODICE
from .dilo.main import DILO
from .sac.main import SAC   # expert for the Gym Pendulum demonstrations

ALGORITHMS = {
    "PPO": PPO,
    "LABCO": LABCO,
    "GAIFO": GAIFO,
    "DIFO": DIFO,
    "LAPO": LAPO,
    "IQLearn": IQLearn,
    "LSIQ": LSIQ,
    "SMODICE": SMODICE,
    "OSMODICE": OSMODICE,
    "DILO": DILO,
    "SAC": SAC,
}

def list_available_algorithms():
    """List all available algorithms."""
    return ALGORITHMS.keys()
