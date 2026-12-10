from .identity import IdentityEncoder
from .conditional_enocders import *

ENCODERS = {
    "identity": IdentityEncoder,
    # flat conditioning encoder for single-vector observations (Gym Pendulum check)
    "direct_conditioning": DirectConditioningEncoder,
    # multi-entity attention encoder with a CLS readout (discriminator/occupancy methods)
    "attention_conditioning": AttentionConditioningEncoder,
    # additive (sum) readout: state-preserving variant for inverse-dynamics methods
    "attention_sum": AttentionConditioningEncoder,
}

def list_available_encoders():
    """List all available encoders."""
    return ENCODERS.keys()
