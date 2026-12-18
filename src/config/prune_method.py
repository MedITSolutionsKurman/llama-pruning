from dataclasses import dataclass


# Enum-like class for the different pruning methods.
@dataclass
class PruneMethod:
    # Legacy methods (kept identical except for bug fixes).
    MK_PRUNE = "mk_prune"
    MK_PRUNE_ADJUSTED = "mk_prune_adjusted"
    MK_PRUNE_ADJUSTED_2 = "mk_prune_adjusted_2"
    MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS = "mk_prune_adjusted_2_with_gradients"

    # New data-aware methods (routed through the scorer registry).
    MAGNITUDE_L2 = "magnitude_l2"
    WANDA = "wanda"
    TAYLOR = "taylor"
    WANDA_TAYLOR = "wanda_taylor"

    # SFT-delta methods: compare base vs post-trained weights to find
    # neurons that changed during fine-tuning. Prune the *unchanged* ones.
    SFT_DELTA = "sft_delta"
    SFT_DELTA_MAGNITUDE = "sft_delta_magnitude"


# Aliases accepted in configs / CLI.
PRUNE_METHOD_ALIASES = {
    "mk": PruneMethod.MK_PRUNE,
    "mka": PruneMethod.MK_PRUNE_ADJUSTED,
    "mka2": PruneMethod.MK_PRUNE_ADJUSTED_2,
    "mka2g": PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS,
    "mag": PruneMethod.MAGNITUDE_L2,
    "magnitude": PruneMethod.MAGNITUDE_L2,
    "wd": PruneMethod.WANDA,
    "tl": PruneMethod.TAYLOR,
    "wt": PruneMethod.WANDA_TAYLOR,
    "sft": PruneMethod.SFT_DELTA,
    "sft_delta": PruneMethod.SFT_DELTA,
    "sdfm": PruneMethod.SFT_DELTA_MAGNITUDE,
    "sft_delta_magnitude": PruneMethod.SFT_DELTA_MAGNITUDE,
}


# Methods that need a forward calibration pass.
METHODS_NEED_CALIBRATION = {
    PruneMethod.WANDA,
    PruneMethod.TAYLOR,
    PruneMethod.WANDA_TAYLOR,
}

# Methods that additionally need gradients during calibration.
METHODS_NEED_GRADIENTS = {
    PruneMethod.TAYLOR,
    PruneMethod.WANDA_TAYLOR,
}

# Methods routed through src.method.scorers (new path).
METHODS_VIA_SCORERS = {
    PruneMethod.MAGNITUDE_L2,
    PruneMethod.WANDA,
    PruneMethod.TAYLOR,
    PruneMethod.WANDA_TAYLOR,
    PruneMethod.SFT_DELTA,
    PruneMethod.SFT_DELTA_MAGNITUDE,
}

# Methods that need a base model loaded for delta computation.
METHODS_NEED_BASE_MODEL = {
    PruneMethod.SFT_DELTA,
    PruneMethod.SFT_DELTA_MAGNITUDE,
}

# Canonical set of all supported pruning methods.
ALL_PRUNE_METHODS = {
    PruneMethod.MK_PRUNE,
    PruneMethod.MK_PRUNE_ADJUSTED,
    PruneMethod.MK_PRUNE_ADJUSTED_2,
    PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS,
    *METHODS_VIA_SCORERS,
}
