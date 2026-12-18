from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch
from torch import nn

from src.config.method_config import MethodConfig
from src.config.prune_method import PruneMethod
from src.func.importance import (
    get_adjusted_importance_2,
    get_adjusted_importance_2_with_gradients,
    get_importance,
)
from src.func.normalize import normalize_weight
from src.method.mkp.adjusted import get_importance as get_adjusted_importance
from src.model.module_spec import MLPArchitecture, ModuleSpecResolver, ResolvedMLP


@dataclass
class PrunedMLPResult:
    new_down_proj: nn.Linear
    new_size: int
    indices_to_keep: torch.Tensor
    keep_mask: torch.Tensor
    removed_mask: torch.Tensor
    new_gate_proj: Optional[nn.Linear] = None
    new_up_proj: Optional[nn.Linear] = None
    new_gate_up_proj: Optional[nn.Linear] = None


def _compute_target_k(
    original_intermediate_size: int,
    prune_percent: float,
    target_size: Optional[int],
) -> int:
    if target_size is not None:
        if target_size >= original_intermediate_size:
            raise ValueError(
                f"Target size must be smaller than the original intermediate size: {original_intermediate_size}"
            )
        k = target_size
    else:
        num_to_prune = min(
            int(prune_percent * original_intermediate_size),
            original_intermediate_size - 1,
        )
        k = original_intermediate_size - num_to_prune

    if k <= 0:
        raise ValueError(
            f"Invalid number of neuron pairs to keep: {k}. Adjust the prune_percent."
        )
    return k


def _resolve_input_mlp(mlp: Union[ResolvedMLP, nn.Module, dict]) -> ResolvedMLP:
    if isinstance(mlp, ResolvedMLP):
        return mlp
    if isinstance(mlp, dict):
        gate = mlp.get("gate_proj")
        up = mlp["up_proj"]
        down = mlp["down_proj"]
        arch = (
            MLPArchitecture.GATED_SEPARATE
            if gate is not None
            else MLPArchitecture.STANDARD_2LAYER
        )
        return ResolvedMLP(
            container=nn.Module(),
            container_attr=None,
            architecture=arch,
            intermediate_size=down.in_features,
            hidden_size=down.out_features,
            gate_proj=gate,
            gate_attr="gate_proj" if gate is not None else None,
            up_proj=up,
            up_attr="up_proj",
            down_proj=down,
            down_attr="down_proj",
        )
    return ModuleSpecResolver().resolve_mlp(mlp)


def _compute_importance(
    resolved: ResolvedMLP,
    prune_method: str,
    use_full_precision: bool,
    gate_up_down_t_weight_weights,
    activations,
    gradients,
    parameters: Optional[MethodConfig],
    precomputed_importance: Optional[torch.Tensor],
) -> torch.Tensor:
    down_w = resolved.get_down_weight()
    device = down_w.device

    if precomputed_importance is not None:
        return precomputed_importance.to(device)

    gate_w = resolved.get_gate_weight()
    up_w = resolved.get_up_weight()
    if gate_w is None:
        raise ValueError(
            f"Legacy pruning method '{prune_method}' requires a gated MLP. "
            "Use a data-aware scorer (magnitude_l2 / wanda / obs / taylor / sft_delta) for 2-layer MLPs."
        )

    if use_full_precision:
        gate_w = gate_w.float()
        up_w = up_w.float()
        down_w = down_w.float()

    if prune_method == PruneMethod.MK_PRUNE:
        return get_importance(
            gate_w,
            up_w,
            down_w.t().contiguous(),
            weights=gate_up_down_t_weight_weights,
            parameters=parameters,
        )
    if prune_method == PruneMethod.MK_PRUNE_ADJUSTED:
        return get_adjusted_importance(
            gate_w,
            up_w,
            down_w.t().contiguous(),
            weights=gate_up_down_t_weight_weights,
            parameters=parameters,
        )
    if prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2:
        return get_adjusted_importance_2(
            gate_w,
            up_w,
            down_w.t().contiguous(),
            weights=gate_up_down_t_weight_weights,
            parameters=parameters,
        )
    if prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS:
        return get_adjusted_importance_2_with_gradients(
            gate_w,
            up_w,
            down_w.contiguous(),
            weights=gate_up_down_t_weight_weights,
            activations=activations,
            gradients=gradients,
            parameters=parameters,
        )
    raise ValueError(f"Unknown prune method: {prune_method}")


def prune_mlp(
    mlp: Union[ResolvedMLP, nn.Module, dict],
    prune_percent: float,
    prune_method: str = "mk_prune",
    use_normalized_weights: bool = False,
    device: str = "cuda",
    use_full_precision: bool = False,
    target_size: Optional[int] = None,
    gate_up_down_t_weight_weights: Optional[list] = (1.0, 1.0, 1.0),
    activations: Optional[np.ndarray] = None,
    gradients: Optional[np.ndarray] = None,
    parameters: Optional[MethodConfig] = None,
    precomputed_importance: Optional[torch.Tensor] = None,
    reconstruct_down_fn=None,
) -> PrunedMLPResult:
    """Prune any supported MLP topology (separate gated, fused gate_up, or 2-layer).

    Preserves biases if present on the source linear modules and optionally
    applies a closed-form reconstruction callback ``reconstruct_down_fn`` to
    compensate ``down_proj`` weights for the removed neurons.
    """
    resolved = _resolve_input_mlp(mlp)
    original_dtype = resolved.down_proj.weight.data.dtype
    target_device = resolved.down_proj.weight.device

    importance_scores = _compute_importance(
        resolved=resolved,
        prune_method=prune_method,
        use_full_precision=use_full_precision,
        gate_up_down_t_weight_weights=gate_up_down_t_weight_weights,
        activations=activations,
        gradients=gradients,
        parameters=parameters,
        precomputed_importance=precomputed_importance,
    )

    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    orig_inter = resolved.intermediate_size
    k = _compute_target_k(orig_inter, prune_percent, target_size)

    _, indices_to_keep = torch.topk(importance_scores, k, largest=True, sorted=True)
    indices_to_keep = indices_to_keep.sort().values

    keep_mask = torch.zeros(orig_inter, dtype=torch.bool, device=indices_to_keep.device)
    keep_mask[indices_to_keep] = True
    removed_mask = ~keep_mask

    # Build new down_proj (common across all architectures).
    down_w = resolved.get_down_weight()
    down_b = resolved.get_down_bias()
    new_down_proj = nn.Linear(
        k, resolved.hidden_size, bias=(down_b is not None)
    ).to(device=target_device, dtype=original_dtype)

    if reconstruct_down_fn is not None:
        reconstructed_w = reconstruct_down_fn(
            down_w, indices_to_keep, removed_mask.nonzero(as_tuple=True)[0]
        )
        new_down_proj.weight.data = reconstructed_w.to(
            device=target_device, dtype=original_dtype
        )
    else:
        pruned_down = down_w[:, indices_to_keep].clone()
        if use_normalized_weights:
            pruned_down = normalize_weight(
                pruned_down.float() if use_full_precision else pruned_down,
                down_w[:, removed_mask],
                down_w,
            )
        new_down_proj.weight.data = pruned_down.to(
            device=target_device, dtype=original_dtype
        )

    if down_b is not None:
        new_down_proj.bias.data = down_b.clone().to(
            device=target_device, dtype=original_dtype
        )

    new_gate_proj = None
    new_up_proj = None
    new_gate_up_proj = None

    if resolved.architecture == MLPArchitecture.GATED_SEPARATE:
        gate_w = resolved.get_gate_weight()
        up_w = resolved.get_up_weight()
        gate_b = resolved.get_gate_bias()
        up_b = resolved.get_up_bias()
        assert gate_w is not None

        new_gate_proj = nn.Linear(
            resolved.hidden_size, k, bias=(gate_b is not None)
        ).to(device=target_device, dtype=original_dtype)
        new_up_proj = nn.Linear(
            resolved.hidden_size, k, bias=(up_b is not None)
        ).to(device=target_device, dtype=original_dtype)

        pruned_gate = gate_w[indices_to_keep, :].clone()
        pruned_up = up_w[indices_to_keep, :].clone()
        if use_normalized_weights:
            pruned_gate = normalize_weight(
                pruned_gate.float() if use_full_precision else pruned_gate,
                gate_w[removed_mask, :],
                gate_w,
            )
            pruned_up = normalize_weight(
                pruned_up.float() if use_full_precision else pruned_up,
                up_w[removed_mask, :],
                up_w,
            )

        new_gate_proj.weight.data = pruned_gate.to(
            device=target_device, dtype=original_dtype
        )
        new_up_proj.weight.data = pruned_up.to(
            device=target_device, dtype=original_dtype
        )
        if gate_b is not None:
            new_gate_proj.bias.data = gate_b[indices_to_keep].clone().to(
                device=target_device, dtype=original_dtype
            )
        if up_b is not None:
            new_up_proj.bias.data = up_b[indices_to_keep].clone().to(
                device=target_device, dtype=original_dtype
            )

    elif resolved.architecture == MLPArchitecture.GATED_FUSED:
        gate_w = resolved.get_gate_weight()
        up_w = resolved.get_up_weight()
        gate_b = resolved.get_gate_bias()
        up_b = resolved.get_up_bias()
        assert gate_w is not None

        has_bias = gate_b is not None and up_b is not None
        new_gate_up_proj = nn.Linear(
            resolved.hidden_size, 2 * k, bias=has_bias
        ).to(device=target_device, dtype=original_dtype)

        pruned_gate = gate_w[indices_to_keep, :].clone()
        pruned_up = up_w[indices_to_keep, :].clone()
        if use_normalized_weights:
            pruned_gate = normalize_weight(
                pruned_gate.float() if use_full_precision else pruned_gate,
                gate_w[removed_mask, :],
                gate_w,
            )
            pruned_up = normalize_weight(
                pruned_up.float() if use_full_precision else pruned_up,
                up_w[removed_mask, :],
                up_w,
            )

        new_gate_up_proj.weight.data = torch.cat([pruned_gate, pruned_up], dim=0).to(
            device=target_device, dtype=original_dtype
        )
        if has_bias:
            new_gate_up_proj.bias.data = torch.cat(
                [gate_b[indices_to_keep], up_b[indices_to_keep]], dim=0
            ).to(device=target_device, dtype=original_dtype)

    else:
        up_w = resolved.get_up_weight()
        up_b = resolved.get_up_bias()
        new_up_proj = nn.Linear(
            resolved.hidden_size, k, bias=(up_b is not None)
        ).to(device=target_device, dtype=original_dtype)

        pruned_up = up_w[indices_to_keep, :].clone()
        if use_normalized_weights:
            pruned_up = normalize_weight(
                pruned_up.float() if use_full_precision else pruned_up,
                up_w[removed_mask, :],
                up_w,
            )
        new_up_proj.weight.data = pruned_up.to(
            device=target_device, dtype=original_dtype
        )
        if up_b is not None:
            new_up_proj.bias.data = up_b[indices_to_keep].clone().to(
                device=target_device, dtype=original_dtype
            )

    return PrunedMLPResult(
        new_gate_proj=new_gate_proj,
        new_up_proj=new_up_proj,
        new_gate_up_proj=new_gate_up_proj,
        new_down_proj=new_down_proj,
        new_size=k,
        indices_to_keep=indices_to_keep,
        keep_mask=keep_mask,
        removed_mask=removed_mask,
    )


def prune_neuron_pairs(
    mlp: Union[ResolvedMLP, nn.Module, dict],
    prune_percent: float,
    prune_method: str = "mk_prune",
    use_normalized_weights: bool = False,
    device: str = "cuda",
    use_full_precision: bool = False,
    target_size: Optional[int] = None,
    gate_up_down_t_weight_weights: Optional[list] = (1.0, 1.0, 1.0),
    activations: Optional[np.ndarray] = None,
    gradients: Optional[np.ndarray] = None,
    parameters: Optional[MethodConfig] = None,
    precomputed_importance: Optional[torch.Tensor] = None,
) -> tuple[nn.Linear, nn.Linear, nn.Linear, int]:
    """Backward-compatible wrapper returning ``(gate, up, down, k)``."""
    result = prune_mlp(
        mlp=mlp,
        prune_percent=prune_percent,
        prune_method=prune_method,
        use_normalized_weights=use_normalized_weights,
        device=device,
        use_full_precision=use_full_precision,
        target_size=target_size,
        gate_up_down_t_weight_weights=gate_up_down_t_weight_weights,
        activations=activations,
        gradients=gradients,
        parameters=parameters,
        precomputed_importance=precomputed_importance,
    )
    return (
        result.new_gate_proj,
        result.new_up_proj,
        result.new_down_proj,
        result.new_size,
    )
