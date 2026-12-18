class PruneFTMethod:
    MLP_ONLY = "mlp_only"
    FULL = "full"
    LAYER_WISE = "layer_wise"
    KD_MLP_ONLY = "kd_mlp_only"
    KD_FULL = "kd_full"


KD_FT_METHODS = {
    PruneFTMethod.KD_MLP_ONLY,
    PruneFTMethod.KD_FULL,
}
