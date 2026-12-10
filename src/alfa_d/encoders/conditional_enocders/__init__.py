from .direct_cond import DirectConditioningEncoder
from .attention_cond import AttentionConditioningEncoder

CONDITIONAL_ENCODERS = {
    "direct_conditioning": DirectConditioningEncoder,
    "attention_conditioning": AttentionConditioningEncoder,
}
