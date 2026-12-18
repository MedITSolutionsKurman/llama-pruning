from dataclasses import dataclass


@dataclass
class PruneMethod:
    # Legacy methods.
    MK_PRUNE = "mk_prune"
    MK_PRUNE_ADJUSTED = "mk_prune_adjusted"
    MK_PRUNE_ADJUSTED_2 = "mk_prune_adjusted_2"
    MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS = "mk_prune_adjusted_2_with_gradients"

    # Data-aware methods (routed through the scorer registry).
    MAGNITUDE_L2 = "magnitude_l2"
    WANDA = "wanda"
    SWIGLU_OUTPUT = "swiglu_output"
    OBS = "obs"
    TAYLOR = "taylor"
    TAYLOR_ACT = "taylor_act"
    WANDA_TAYLOR = "wanda_taylor"

    # Base-vs-final (SFT-delta / movement) methods.
    SFT_DELTA = "sft_delta"
    SFT_DELTA_MAGNITUDE = "sft_delta_magnitude"
    SFT_MOVEMENT = "sft_movement"
    SFT_WANDA = "sft_wanda"
    SFT_OBS = "sft_obs"


PRUNE_METHOD_ALIASES = {
    "mk": PruneMethod.MK_PRUNE,
    "mka": PruneMethod.MK_PRUNE_ADJUSTED,
    "mka2": PruneMethod.MK_PRUNE_ADJUSTED_2,
    "mka2g": PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS,
    "mag": PruneMethod.MAGNITUDE_L2,
    "magnitude": PruneMethod.MAGNITUDE_L2,
    "wd": PruneMethod.WANDA,
    "out": PruneMethod.SWIGLU_OUTPUT,
    "flap": PruneMethod.SWIGLU_OUTPUT,
    "obs_ridge": PruneMethod.OBS,
    "tl": PruneMethod.TAYLOR,
    "tla": PruneMethod.TAYLOR_ACT,
    "act_taylor": PruneMethod.TAYLOR_ACT,
    "wt": PruneMethod.WANDA_TAYLOR,
    "sft": PruneMethod.SFT_DELTA,
    "sft_delta": PruneMethod.SFT_DELTA,
    "sdfm": PruneMethod.SFT_DELTA_MAGNITUDE,
    "sft_delta_magnitude": PruneMethod.SFT_DELTA_MAGNITUDE,
    "sftm": PruneMethod.SFT_MOVEMENT,
    "movement": PruneMethod.SFT_MOVEMENT,
    "swd": PruneMethod.SFT_WANDA,
    "sobs": PruneMethod.SFT_OBS,
    "sft_hybrid": PruneMethod.SFT_OBS,
}


# Methods that need a forward calibration pass.
METHODS_NEED_CALIBRATION = {
    PruneMethod.WANDA,
    PruneMethod.SWIGLU_OUTPUT,
    PruneMethod.OBS,
    PruneMethod.TAYLOR,
    PruneMethod.TAYLOR_ACT,
    PruneMethod.WANDA_TAYLOR,
    PruneMethod.SFT_WANDA,
    PruneMethod.SFT_OBS,
}

# Methods that need full weight-gradient matrices during calibration.
METHODS_NEED_GRADIENTS = {
    PruneMethod.TAYLOR,
    PruneMethod.WANDA_TAYLOR,
}

# Methods that need lightweight 1D activation-gradient products |z * dL/dz|.
METHODS_NEED_ACT_GRADS = {
    PruneMethod.TAYLOR_ACT,
}

# Methods that need the down_proj activation Gram matrix G = Z^T Z.
METHODS_NEED_GRAM = {
    PruneMethod.OBS,
    PruneMethod.SFT_OBS,
}

# Methods routed through src.method.scorers.
METHODS_VIA_SCORERS = {
    PruneMethod.MAGNITUDE_L2,
    PruneMethod.WANDA,
    PruneMethod.SWIGLU_OUTPUT,
    PruneMethod.OBS,
    PruneMethod.TAYLOR,
    PruneMethod.TAYLOR_ACT,
    PruneMethod.WANDA_TAYLOR,
    PruneMethod.SFT_DELTA,
    PruneMethod.SFT_DELTA_MAGNITUDE,
    PruneMethod.SFT_MOVEMENT,
    PruneMethod.SFT_WANDA,
    PruneMethod.SFT_OBS,
}

# Methods that need a base model loaded for delta computation.
METHODS_NEED_BASE_MODEL = {
    PruneMethod.SFT_DELTA,
    PruneMethod.SFT_DELTA_MAGNITUDE,
    PruneMethod.SFT_MOVEMENT,
    PruneMethod.SFT_WANDA,
    PruneMethod.SFT_OBS,
}

ALL_PRUNE_METHODS = {
    PruneMethod.MK_PRUNE,
    PruneMethod.MK_PRUNE_ADJUSTED,
    PruneMethod.MK_PRUNE_ADJUSTED_2,
    PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS,
    *METHODS_VIA_SCORERS,
}
