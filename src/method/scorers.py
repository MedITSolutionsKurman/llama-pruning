"""Data-aware and delta-aware structured-pruning scorers.

Each scorer returns a per-neuron importance tensor of shape ``[intermediate_size]``
for the resolved MLP layer it is given. Higher score = more important = keep.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Union

import torch
import torch.nn as nn

from src.calibration.stats import ProjStats
from src.config.method_config import MethodConfig
from src.func.normalize import normalize_user_weights
from src.model.module_spec import ModuleSpecResolver, ResolvedMLP


@dataclass
class ScorerSpec:
    name: str
    fn: Callable
    needs_calibration: bool = False
    needs_grads: bool = False
    needs_gram: bool = False
    needs_act_grads: bool = False
    needs_base: bool = False


_REGISTRY: Dict[str, ScorerSpec] = {}


def register(
    name: str,
    needs_calibration: bool = False,
    needs_grads: bool = False,
    needs_gram: bool = False,
    needs_act_grads: bool = False,
    needs_base: bool = False,
):
    def deco(fn):
        _REGISTRY[name] = ScorerSpec(
            name=name,
            fn=fn,
            needs_calibration=needs_calibration,
            needs_grads=needs_grads,
            needs_gram=needs_gram,
            needs_act_grads=needs_act_grads,
            needs_base=needs_base,
        )
        return fn

    return deco


def get_scorer(name: str) -> Optional[ScorerSpec]:
    return _REGISTRY.get(name)


def list_scorers() -> Dict[str, ScorerSpec]:
    return dict(_REGISTRY)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _ensure_resolved(mlp: Union[ResolvedMLP, nn.Module]) -> ResolvedMLP:
    if isinstance(mlp, ResolvedMLP):
        return mlp
    return ModuleSpecResolver().resolve_mlp(mlp)


def _normalized_weights(
    parameters: Optional[MethodConfig],
    weights_override: Optional[Sequence[float]] = None,
    default=(1.0, 1.0, 1.0),
):
    if parameters is not None and parameters.weights:
        weights = list(parameters.weights)
    elif weights_override is not None:
        weights = list(weights_override)
    else:
        weights = list(default)

    if len(weights) < 3:
        weights = weights + [0.0] * (3 - len(weights))
    elif len(weights) > 3:
        weights = weights[:3]
    return normalize_user_weights(weights)


def _rms_norm(t: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Outlier-robust RMS normalization (unlike .max(), a single sink neuron
    cannot squash the other 99.99% of scores toward zero)."""
    rms = torch.sqrt(t.float().pow(2).mean().clamp_min(0.0))
    return t.float() / (rms + eps)


def _row_l2(w: torch.Tensor) -> torch.Tensor:
    return torch.norm(w.float(), p=2, dim=1)


def _combine(
    gate: Optional[torch.Tensor],
    up: torch.Tensor,
    down: torch.Tensor,
    weights,
) -> torch.Tensor:
    """Weighted quadratic mean of component scores after RMS normalization."""
    g, u, d = weights
    up_n = _rms_norm(up)
    down_n = _rms_norm(down)
    if gate is None:
        total = u + d
        if total > 0:
            u, d = u / total, d / total
        return torch.sqrt((up_n * u).pow(2) + (down_n * d).pow(2))
    gate_n = _rms_norm(gate)
    return torch.sqrt((gate_n * g).pow(2) + (up_n * u).pow(2) + (down_n * d).pow(2))


# -----------------------------------------------------------------------------
# magnitude_l2 — calibration-free baseline
# -----------------------------------------------------------------------------


@register("magnitude_l2")
def magnitude_l2(
    mlp: Union[ResolvedMLP, nn.Module],
    parameters: Optional[MethodConfig] = None,
    weights_override: Optional[Sequence[float]] = None,
    **_,
) -> torch.Tensor:
    resolved = _ensure_resolved(mlp)
    gate_w = resolved.get_gate_weight()
    up_w = resolved.get_up_weight()
    down_w = resolved.get_down_weight()

    gate = _row_l2(gate_w) if gate_w is not None else None
    up = _row_l2(up_w)
    down = torch.norm(down_w.float(), p=2, dim=0)

    weights = _normalized_weights(parameters, weights_override)
    return _combine(gate, up, down, weights)


# -----------------------------------------------------------------------------
# wanda — |W| weighted by activation column L2 norms
# -----------------------------------------------------------------------------


@register("wanda", needs_calibration=True)
def wanda(
    mlp: Union[ResolvedMLP, nn.Module],
    parameters: Optional[MethodConfig] = None,
    weights_override: Optional[Sequence[float]] = None,
    stats: Optional[Dict[str, ProjStats]] = None,
    **_,
) -> torch.Tensor:
    if stats is None:
        raise ValueError("wanda scorer requires calibration statistics")

    resolved = _ensure_resolved(mlp)
    gate_w = resolved.get_gate_weight()
    up_w = resolved.get_up_weight()
    down_w = resolved.get_down_weight()
    device = down_w.device

    up_act = stats["up_proj"].input_l2().to(device)
    down_act = stats["down_proj"].input_l2().to(device)

    gate_score = None
    if gate_w is not None and "gate_proj" in stats:
        gate_act = stats["gate_proj"].input_l2().to(device)
        gate_score = torch.sqrt(((gate_w.float() * gate_act).pow(2)).sum(dim=1))

    up_score = torch.sqrt(((up_w.float() * up_act).pow(2)).sum(dim=1))
    down_score = down_act * torch.norm(down_w.float(), p=2, dim=0)

    weights = _normalized_weights(parameters, weights_override)
    return _combine(gate_score, up_score, down_score, weights)


# -----------------------------------------------------------------------------
# taylor — first-order Taylor / Fisher-style score
# -----------------------------------------------------------------------------


@register("taylor", needs_calibration=True, needs_grads=True)
def taylor(
    mlp: Union[ResolvedMLP, nn.Module],
    parameters: Optional[MethodConfig] = None,
    weights_override: Optional[Sequence[float]] = None,
    stats: Optional[Dict[str, ProjStats]] = None,
    **_,
) -> torch.Tensor:
    if stats is None:
        raise ValueError("taylor scorer requires calibration statistics")

    resolved = _ensure_resolved(mlp)
    gate_w = resolved.get_gate_weight()
    up_w = resolved.get_up_weight().float()
    down_w = resolved.get_down_weight().float()

    required = ["up_proj", "down_proj"]
    if gate_w is not None:
        required.append("gate_proj")
    for proj in required:
        if proj not in stats or stats[proj].weight_grad_sq_sum is None:
            raise ValueError(
                "taylor scorer requires gradient calibration (collect_grads=True)"
            )

    gate_score = None
    if gate_w is not None:
        gw = gate_w.float()
        gate_gsq = stats["gate_proj"].weight_grad_sq_sum.to(gw.device)
        gate_score = torch.sqrt((gw.pow(2) * gate_gsq).sum(dim=1))

    up_gsq = stats["up_proj"].weight_grad_sq_sum.to(up_w.device)
    down_gsq = stats["down_proj"].weight_grad_sq_sum.to(down_w.device)

    up_score = torch.sqrt((up_w.pow(2) * up_gsq).sum(dim=1))
    down_score = torch.sqrt((down_w.pow(2) * down_gsq).sum(dim=0))

    weights = _normalized_weights(parameters, weights_override)
    return _combine(gate_score, up_score, down_score, weights)


# -----------------------------------------------------------------------------
# wanda_taylor — Wanda activations combined with Taylor importance
# -----------------------------------------------------------------------------


@register("wanda_taylor", needs_calibration=True, needs_grads=True)
def wanda_taylor(
    mlp: Union[ResolvedMLP, nn.Module],
    parameters: Optional[MethodConfig] = None,
    weights_override: Optional[Sequence[float]] = None,
    stats: Optional[Dict[str, ProjStats]] = None,
    **_,
) -> torch.Tensor:
    w_score = wanda(
        mlp, parameters=parameters, weights_override=weights_override, stats=stats
    )
    t_score = taylor(
        mlp, parameters=parameters, weights_override=weights_override, stats=stats
    )
    return torch.sqrt(_rms_norm(w_score) * _rms_norm(t_score))


# -----------------------------------------------------------------------------
# sft_delta — prune neurons that *didn't* change during post-training
# -----------------------------------------------------------------------------


def _delta_norm(current: torch.Tensor, base: torch.Tensor, dim: int) -> torch.Tensor:
    """Per-neuron L2 norm of (current - base) along ``dim`` (device-safe)."""
    curr_f = current.float()
    base_f = base.to(device=curr_f.device, dtype=torch.float32)
    return torch.norm(curr_f - base_f, p=2, dim=dim)


@register("sft_delta", needs_base=True)
def sft_delta(
    mlp: Union[ResolvedMLP, nn.Module],
    parameters: Optional[MethodConfig] = None,
    weights_override: Optional[Sequence[float]] = None,
    base_gate: Optional[torch.Tensor] = None,
    base_up: Optional[torch.Tensor] = None,
    base_down: Optional[torch.Tensor] = None,
    **_,
) -> torch.Tensor:
    resolved = _ensure_resolved(mlp)
    gate_w = resolved.get_gate_weight()
    up_w = resolved.get_up_weight()
    down_w = resolved.get_down_weight()

    if base_up is None or base_down is None or (gate_w is not None and base_gate is None):
        raise ValueError(
            "sft_delta scorer requires base weight tensors. Pass --base_model_path."
        )

    gate_delta = _delta_norm(gate_w, base_gate, dim=1) if gate_w is not None else None
    up_delta = _delta_norm(up_w, base_up, dim=1)
    down_delta = _delta_norm(down_w, base_down, dim=0)

    weights = _normalized_weights(parameters, weights_override)
    return _combine(gate_delta, up_delta, down_delta, weights)


@register("sft_delta_magnitude", needs_base=True)
def sft_delta_magnitude(
    mlp: Union[ResolvedMLP, nn.Module],
    parameters: Optional[MethodConfig] = None,
    weights_override: Optional[Sequence[float]] = None,
    base_gate: Optional[torch.Tensor] = None,
    base_up: Optional[torch.Tensor] = None,
    base_down: Optional[torch.Tensor] = None,
    sft_delta_beta: float = 0.5,
    **_,
) -> torch.Tensor:
    """Soft-OR union of SFT-delta and weight magnitude after RMS normalization.

    Preserves BOTH strongly-changed SFT neurons and large unchanged foundational
    neurons (unlike geometric mean, which zeroes out unchanged base neurons).
    """
    delta_score = sft_delta(
        mlp,
        parameters=parameters,
        weights_override=weights_override,
        base_gate=base_gate,
        base_up=base_up,
        base_down=base_down,
    )
    mag_score = magnitude_l2(
        mlp, parameters=parameters, weights_override=weights_override
    )
    beta = float(max(0.0, min(1.0, sft_delta_beta)))
    d_n = _rms_norm(delta_score)
    m_n = _rms_norm(mag_score)
    return torch.sqrt((1.0 - beta) * m_n.pow(2) + beta * d_n.pow(2))


# Register advanced OBS / SwiGLU / activation-Taylor / SFT-hybrid scorers.
import src.method.advanced_scorers  # noqa: E402, F401
