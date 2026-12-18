"""Advanced structured pruning scorers:
  * swiglu_output — exact post-nonlinearity output energy ||z_k||_2 * ||W_down[:, k]||_2
  * obs           — Optimal Brain Surgeon collinearity-aware saliency via G = Z^T Z
  * taylor_act    — lightweight 1D neuron-level activation-Taylor |z_k * dL/dz_k|
  * sft_movement  — weight-decay-adjusted signed movement + directional rotation
  * sft_wanda     — soft-OR hybrid of swiglu_output + functional SFT movement
  * sft_obs       — soft-OR hybrid of OBS + functional SFT movement
"""

from typing import Dict, Optional, Sequence, Union

import torch
import torch.nn as nn

from src.calibration.stats import ProjStats
from src.config.method_config import MethodConfig
from src.method.reconstruct import compute_obs_importance
from src.method.scorers import (
    _combine,
    _ensure_resolved,
    _normalized_weights,
    _rms_norm,
    register,
    wanda,
)
from src.model.module_spec import ResolvedMLP


def _decay_adjusted_delta(
    current: torch.Tensor,
    base: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Remove global scalar weight-decay shrinkage before computing delta.

    Under AdamW decoupled weight decay, untouched weights shrink uniformly to
    ``alpha * W_base``. Projecting out the optimal per-matrix scalar
    ``alpha* = <W_final, W_base> / ||W_base||_F^2`` isolates genuine gradient
    updates from weight-decay drift.
    """
    curr_f = current.float()
    base_f = base.to(device=curr_f.device, dtype=torch.float32)
    denom = base_f.pow(2).sum()
    if denom.item() > eps:
        alpha = (curr_f * base_f).sum() / denom
        # Only remove shrinkage/slight rescaling; guard against negative flip.
        alpha = alpha.clamp(min=0.0)
    else:
        alpha = torch.tensor(1.0, device=curr_f.device, dtype=torch.float32)
    delta_adj = curr_f - alpha * base_f
    return curr_f, base_f, delta_adj


def _signed_movement_score(
    current: torch.Tensor,
    base: torch.Tensor,
    dim: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Per-neuron recruited movement + directional rotation score.

    * Recruited movement: max(0, <w_final, delta_adj>) / (||w_final||_2 + eps)
      High when post-training amplified a neuron away from zero; 0 when SFT
      actively suppressed it toward zero.
    * Directional rotation: ||delta_adj||_2 * (1 - cos(w_final, w_base))
      Captures neurons whose feature direction rotated even if norm stayed flat.
    """
    curr_f, base_f, delta_adj = _decay_adjusted_delta(current, base, eps=eps)

    curr_norm = torch.norm(curr_f, p=2, dim=dim).clamp_min(eps)
    base_norm = torch.norm(base_f, p=2, dim=dim).clamp_min(eps)
    delta_norm = torch.norm(delta_adj, p=2, dim=dim)

    inner = (curr_f * delta_adj).sum(dim=dim)
    recruited = torch.clamp(inner, min=0.0) / curr_norm

    cos_sim = ((curr_f * base_f).sum(dim=dim) / (curr_norm * base_norm)).clamp(-1.0, 1.0)
    rotation = delta_norm * (1.0 - cos_sim)

    return recruited + rotation


def _soft_or_fuse(
    foundational: torch.Tensor,
    sft_signal: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    """RMS-normalized L2 soft-OR union of foundational and SFT-delta scores.

    Unlike geometric mean (which zeros out unchanged foundational neurons),
    a neuron scores high if it is EITHER strongly needed for base fluency OR
    strongly recruited by post-training.
    """
    beta = float(max(0.0, min(1.0, beta)))
    f_n = _rms_norm(foundational)
    s_n = _rms_norm(sft_signal)
    return torch.sqrt((1.0 - beta) * f_n.pow(2) + beta * s_n.pow(2))


# -----------------------------------------------------------------------------
# swiglu_output — exact post-nonlinearity neuron output energy
# -----------------------------------------------------------------------------


@register("swiglu_output", needs_calibration=True)
def swiglu_output(
    mlp: Union[ResolvedMLP, nn.Module],
    stats: Optional[Dict[str, ProjStats]] = None,
    **_,
) -> torch.Tensor:
    """Exact L2 output energy removed by pruning neuron k: ||z_k||_2 * ||W_down[:, k]||_2.

    Scale-invariant to (up * alpha, down / alpha) rescaling and reflects
    post-SiLU gating directly (zeroing out dead negative-SiLU neurons).
    """
    if stats is None or "down_proj" not in stats:
        raise ValueError("swiglu_output scorer requires down_proj calibration stats")

    resolved = _ensure_resolved(mlp)
    down_w = resolved.get_down_weight()
    down_act = stats["down_proj"].input_l2().to(down_w.device)
    return down_act * torch.norm(down_w.float(), p=2, dim=0)


# -----------------------------------------------------------------------------
# obs — Optimal Brain Surgeon collinearity-aware saliency
# -----------------------------------------------------------------------------


@register("obs", needs_calibration=True, needs_gram=True)
def obs(
    mlp: Union[ResolvedMLP, nn.Module],
    stats: Optional[Dict[str, ProjStats]] = None,
    ridge_damping: float = 1e-2,
    **_,
) -> torch.Tensor:
    """OBS leave-one-out saliency using the down_proj activation Gram matrix G = Z^T Z."""
    if stats is None or "down_proj" not in stats or stats["down_proj"].input_gram is None:
        raise ValueError("obs scorer requires down_proj Gram matrix calibration (collect_gram=True)")

    resolved = _ensure_resolved(mlp)
    return compute_obs_importance(
        down_weight=resolved.get_down_weight(),
        gram=stats["down_proj"].input_gram,
        damping=ridge_damping,
    )


# -----------------------------------------------------------------------------
# taylor_act — lightweight 1D neuron-level activation-Taylor
# -----------------------------------------------------------------------------


@register("taylor_act", needs_calibration=True, needs_act_grads=True)
def taylor_act(
    mlp: Union[ResolvedMLP, nn.Module],
    stats: Optional[Dict[str, ProjStats]] = None,
    **_,
) -> torch.Tensor:
    """First-order group Taylor importance |z_k * dL/dz_k| accumulated over valid tokens.

    Uses a single 1D vector of size [intermediate_size] per layer (~1000x less
    RAM than full weight-gradient matrices) and is invariant to up/down rescaling.
    """
    if (
        stats is None
        or "down_proj" not in stats
        or stats["down_proj"].act_grad_abs_sum is None
    ):
        raise ValueError(
            "taylor_act scorer requires activation-gradient calibration (collect_act_grads=True)"
        )

    resolved = _ensure_resolved(mlp)
    device = resolved.get_down_weight().device
    return stats["down_proj"].act_grad_abs_sum.to(device=device, dtype=torch.float32)


# -----------------------------------------------------------------------------
# sft_movement — decay-adjusted signed movement + rotation (base vs. final)
# -----------------------------------------------------------------------------


@register("sft_movement", needs_base=True)
def sft_movement(
    mlp: Union[ResolvedMLP, nn.Module],
    parameters: Optional[MethodConfig] = None,
    weights_override: Optional[Sequence[float]] = None,
    base_gate: Optional[torch.Tensor] = None,
    base_up: Optional[torch.Tensor] = None,
    base_down: Optional[torch.Tensor] = None,
    **_,
) -> torch.Tensor:
    """Weight-decay-adjusted signed SFT movement + directional rotation."""
    resolved = _ensure_resolved(mlp)
    gate_w = resolved.get_gate_weight()
    up_w = resolved.get_up_weight()
    down_w = resolved.get_down_weight()

    if base_up is None or base_down is None or (gate_w is not None and base_gate is None):
        raise ValueError(
            "sft_movement scorer requires base weight tensors. Pass --base_model_path."
        )

    gate_m = _signed_movement_score(gate_w, base_gate, dim=1) if gate_w is not None else None
    up_m = _signed_movement_score(up_w, base_up, dim=1)
    down_m = _signed_movement_score(down_w, base_down, dim=0)

    weights = _normalized_weights(parameters, weights_override)
    return _combine(gate_m, up_m, down_m, weights)


# -----------------------------------------------------------------------------
# sft_wanda — soft-OR fusion of exact SwiGLU output energy + functional SFT delta
# -----------------------------------------------------------------------------


def _functional_sft_signal(
    resolved: ResolvedMLP,
    stats: Dict[str, ProjStats],
    base_gate: Optional[torch.Tensor],
    base_up: torch.Tensor,
    base_down: torch.Tensor,
    parameters: Optional[MethodConfig],
    weights_override: Optional[Sequence[float]],
) -> torch.Tensor:
    """Activation-weighted down_proj delta combined with signed SFT movement."""
    down_w = resolved.get_down_weight()
    down_act = stats["down_proj"].input_l2().to(down_w.device)
    _, _, down_delta_adj = _decay_adjusted_delta(down_w, base_down)
    func_down_delta = down_act * torch.norm(down_delta_adj, p=2, dim=0)

    move = sft_movement(
        resolved,
        parameters=parameters,
        weights_override=weights_override,
        base_gate=base_gate,
        base_up=base_up,
        base_down=base_down,
    )
    return _soft_or_fuse(func_down_delta, move, beta=0.5)


@register("sft_wanda", needs_calibration=True, needs_base=True)
def sft_wanda(
    mlp: Union[ResolvedMLP, nn.Module],
    parameters: Optional[MethodConfig] = None,
    weights_override: Optional[Sequence[float]] = None,
    stats: Optional[Dict[str, ProjStats]] = None,
    base_gate: Optional[torch.Tensor] = None,
    base_up: Optional[torch.Tensor] = None,
    base_down: Optional[torch.Tensor] = None,
    sft_delta_beta: float = 0.2,
    **_,
) -> torch.Tensor:
    """Soft-OR hybrid of full 3-projection Wanda and functional SFT movement."""
    if stats is None or "down_proj" not in stats:
        raise ValueError("sft_wanda scorer requires calibration statistics")
    if base_up is None or base_down is None:
        raise ValueError("sft_wanda scorer requires --base_model_path")

    resolved = _ensure_resolved(mlp)
    if "up_proj" in stats:
        foundational = wanda(
            resolved,
            parameters=parameters,
            weights_override=weights_override,
            stats=stats,
        )
    else:
        foundational = swiglu_output(resolved, stats=stats)
    sft_sig = _functional_sft_signal(
        resolved,
        stats=stats,
        base_gate=base_gate,
        base_up=base_up,
        base_down=base_down,
        parameters=parameters,
        weights_override=weights_override,
    )
    return _soft_or_fuse(foundational, sft_sig, beta=sft_delta_beta)


# -----------------------------------------------------------------------------
# sft_obs — flagship soft-OR hybrid of OBS saliency + functional SFT movement
# -----------------------------------------------------------------------------


@register("sft_obs", needs_calibration=True, needs_gram=True, needs_base=True)
def sft_obs(
    mlp: Union[ResolvedMLP, nn.Module],
    parameters: Optional[MethodConfig] = None,
    weights_override: Optional[Sequence[float]] = None,
    stats: Optional[Dict[str, ProjStats]] = None,
    base_gate: Optional[torch.Tensor] = None,
    base_up: Optional[torch.Tensor] = None,
    base_down: Optional[torch.Tensor] = None,
    sft_delta_beta: float = 0.5,
    ridge_damping: float = 1e-2,
    **_,
) -> torch.Tensor:
    """Flagship base-vs-final + data-aware scorer: OBS saliency fused via soft-OR
    with activation-weighted decay-adjusted SFT movement.

    Protects BOTH foundational unique neurons (OBS) and post-training recruited
    neurons (functional SFT movement), pairing naturally with Ridge reconstruction.
    """
    if stats is None or "down_proj" not in stats or stats["down_proj"].input_gram is None:
        raise ValueError("sft_obs scorer requires Gram matrix calibration (collect_gram=True)")
    if base_up is None or base_down is None:
        raise ValueError("sft_obs scorer requires --base_model_path")

    resolved = _ensure_resolved(mlp)
    foundational = obs(resolved, stats=stats, ridge_damping=ridge_damping)
    sft_sig = _functional_sft_signal(
        resolved,
        stats=stats,
        base_gate=base_gate,
        base_up=base_up,
        base_down=base_down,
        parameters=parameters,
        weights_override=weights_override,
    )
    return _soft_or_fuse(foundational, sft_sig, beta=sft_delta_beta)
