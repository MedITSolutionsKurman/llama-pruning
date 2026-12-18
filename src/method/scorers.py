"""Data-aware structured-pruning scorers.

Each scorer returns a per-neuron importance tensor of shape `[intermediate_size]`
for the MLP layer it is given. Higher score = more important = keep.

The registry pattern means new methods can be added without touching the
dispatch tree in `mk_prune.prune_neuron_pairs` — just `@register("name")`.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn

from src.calibration.stats import CalibrationStats, ProjStats
from src.config.method_config import MethodConfig
from src.func.normalize import normalize_user_weights


@dataclass
class ScorerSpec:
    name: str
    fn: Callable
    needs_calibration: bool = False
    needs_grads: bool = False


_REGISTRY: Dict[str, ScorerSpec] = {}


def register(name: str, needs_calibration: bool = False, needs_grads: bool = False):
    def deco(fn):
        _REGISTRY[name] = ScorerSpec(
            name=name, fn=fn, needs_calibration=needs_calibration, needs_grads=needs_grads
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


def _normalized_weights(parameters: Optional[MethodConfig], default=(1.0, 1.0, 1.0)):
    weights = list(parameters.weights) if parameters is not None and parameters.weights else list(default)
    # Pad / truncate to 3 entries for gate/up/down.
    if len(weights) < 3:
        weights = weights + [0.0] * (3 - len(weights))
    elif len(weights) > 3:
        weights = weights[:3]
    return normalize_user_weights(weights)


def _row_l2(w: torch.Tensor) -> torch.Tensor:
    """L2 norm along input dim (returns one value per output row)."""
    return torch.norm(w.float(), p=2, dim=1)


def _combine(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor, weights):
    """Quadratic mean of three per-neuron component scores under weights.

    Each component is max-normalized first so projections with different input
    dimensionalities (gate/up share hidden_dim; down has intermediate_dim) can
    be compared on a common scale. Without this, the wider projection
    systematically dominates and pruning quality degrades sharply.
    """
    eps = 1e-8
    gate = gate / (gate.max() + eps)
    up = up / (up.max() + eps)
    down = down / (down.max() + eps)
    g, u, d = weights
    return torch.sqrt((gate * g).pow(2) + (up * u).pow(2) + (down * d).pow(2))


# -----------------------------------------------------------------------------
# magnitude_l2 — calibration-free baseline (Wanda without activations)
# -----------------------------------------------------------------------------


@register("magnitude_l2")
def magnitude_l2(
    mlp: nn.Module,
    parameters: Optional[MethodConfig] = None,
    stats: Optional[Dict[str, ProjStats]] = None,
    **_,
) -> torch.Tensor:
    """Per-neuron L2 norm of weights along the matching input/output dim.

    Cheap, no calibration data needed. Stronger baseline than max-abs because
    a single outlier weight can't dominate the score for a row.
    """
    gate = _row_l2(mlp.gate_proj.weight.data)
    up = _row_l2(mlp.up_proj.weight.data)
    # For down_proj the intermediate dim is the *input* (columns) → norm along dim=0.
    down = torch.norm(mlp.down_proj.weight.data.float(), p=2, dim=0)

    weights = _normalized_weights(parameters)
    return _combine(gate, up, down, weights)


# -----------------------------------------------------------------------------
# wanda — |W| weighted by activation column L2 norms
# -----------------------------------------------------------------------------


@register("wanda", needs_calibration=True)
def wanda(
    mlp: nn.Module,
    parameters: Optional[MethodConfig] = None,
    stats: Optional[Dict[str, ProjStats]] = None,
    **_,
) -> torch.Tensor:
    """Wanda (Sun et al., 2023) reduced to per-neuron structured score.

    Per-element importance is `|W_ij| * ||X_:,j||_2`. We reduce over the
    input dim of each projection to get a per-neuron score, then combine
    gate / up / down with the same Euclidean mean as the other methods.
    """
    if stats is None:
        raise ValueError("wanda scorer requires calibration statistics")

    gate_act = stats["gate_proj"].input_l2().to(mlp.gate_proj.weight.device)
    up_act = stats["up_proj"].input_l2().to(mlp.up_proj.weight.device)
    down_act = stats["down_proj"].input_l2().to(mlp.down_proj.weight.device)

    # Per row i of gate/up: sqrt(sum_j (W_ij * sigma_j)^2)
    gate_score = torch.sqrt(((mlp.gate_proj.weight.data.float() * gate_act).pow(2)).sum(dim=1))
    up_score = torch.sqrt(((mlp.up_proj.weight.data.float() * up_act).pow(2)).sum(dim=1))
    # For down_proj the intermediate neuron is the input column j.
    # Per column j: sqrt(sum_i (W_ij * a_j)^2) = a_j * sqrt(sum_i W_ij^2).
    down_score = down_act * torch.norm(mlp.down_proj.weight.data.float(), p=2, dim=0)

    weights = _normalized_weights(parameters)
    return _combine(gate_score, up_score, down_score, weights)


# -----------------------------------------------------------------------------
# taylor — first-order Taylor / Fisher-style score
# -----------------------------------------------------------------------------


@register("taylor", needs_calibration=True, needs_grads=True)
def taylor(
    mlp: nn.Module,
    parameters: Optional[MethodConfig] = None,
    stats: Optional[Dict[str, ProjStats]] = None,
    **_,
) -> torch.Tensor:
    """Taylor importance: per-element `|W_ij * dL/dW_ij|`, reduced per neuron.

    Approximates the expected drop in loss from zeroing a single weight under
    a first-order Taylor expansion. We aggregate over the calibration set's
    per-batch gradients (via `weight_grad_sq_sum`), which is the standard
    Fisher-information surrogate.
    """
    if stats is None:
        raise ValueError("taylor scorer requires calibration statistics")
    for proj in ("gate_proj", "up_proj", "down_proj"):
        if stats[proj].weight_grad_sq_sum is None:
            raise ValueError(
                "taylor scorer requires gradient calibration (collect_grads=True)"
            )

    gate_w = mlp.gate_proj.weight.data.float()
    up_w = mlp.up_proj.weight.data.float()
    down_w = mlp.down_proj.weight.data.float()

    gate_gsq = stats["gate_proj"].weight_grad_sq_sum.to(gate_w.device)
    up_gsq = stats["up_proj"].weight_grad_sq_sum.to(up_w.device)
    down_gsq = stats["down_proj"].weight_grad_sq_sum.to(down_w.device)

    # Per-element score = (W * sqrt(E[grad^2]))^2 then reduce per neuron.
    gate_score = torch.sqrt((gate_w.pow(2) * gate_gsq).sum(dim=1))
    up_score = torch.sqrt((up_w.pow(2) * up_gsq).sum(dim=1))
    down_score = torch.sqrt((down_w.pow(2) * down_gsq).sum(dim=0))

    weights = _normalized_weights(parameters)
    return _combine(gate_score, up_score, down_score, weights)


# -----------------------------------------------------------------------------
# wanda_taylor — Wanda activations multiplied by Taylor importance
# -----------------------------------------------------------------------------


@register("wanda_taylor", needs_calibration=True, needs_grads=True)
def wanda_taylor(
    mlp: nn.Module,
    parameters: Optional[MethodConfig] = None,
    stats: Optional[Dict[str, ProjStats]] = None,
    **_,
) -> torch.Tensor:
    """Hybrid: combine Wanda's activation signal with Taylor's gradient signal.

    Often more robust than either alone — Wanda catches "this column sees big
    activations", Taylor catches "this column matters for the loss".
    """
    w_score = wanda(mlp, parameters=parameters, stats=stats)
    t_score = taylor(mlp, parameters=parameters, stats=stats)
    # Geometric-mean-ish combination after per-method max-normalization.
    eps = 1e-8
    w_norm = w_score / (w_score.max() + eps)
    t_norm = t_score / (t_score.max() + eps)
    return torch.sqrt(w_norm * t_norm)


# -----------------------------------------------------------------------------
# sft_delta — prune neurons that *didn't* change during post-training
# -----------------------------------------------------------------------------


def _delta_norm(current: torch.Tensor, base: torch.Tensor, dim: int) -> torch.Tensor:
    """Per-neuron L2 norm of (current − base) along `dim`."""
    return torch.norm((current.float() - base.float()).abs(), p=2, dim=dim)


@register("sft_delta")
def sft_delta(
    mlp: nn.Module,
    parameters: Optional[MethodConfig] = None,
    base_gate: Optional[torch.Tensor] = None,
    base_up: Optional[torch.Tensor] = None,
    base_down: Optional[torch.Tensor] = None,
    **_,
) -> torch.Tensor:
    """SFT-delta importance: ‖W_current − W_base‖₂ per neuron.

    Neurons that *changed* during post-training (SFT/RLVR/DPO) carry the
    task-specific knowledge.  Neurons that stayed near their base values are
    generic and safe to prune.  This scorer returns the delta magnitude as
    the importance score — high delta = keep, low delta = prune.

    Requires `base_gate`/`base_up`/`base_down` (the base model's weight
    tensors for this layer, already on CPU).  The caller (``update_model``)
    extracts these from the base model and releases the base model before
    the pruning loop starts.
    """
    if base_gate is None or base_up is None or base_down is None:
        raise ValueError(
            "sft_delta scorer requires base_gate/base_up/base_down tensors "
            "(the base model's MLP weights). Pass --base_model_path."
        )

    gate_delta = _delta_norm(mlp.gate_proj.weight.data, base_gate, dim=1)
    up_delta = _delta_norm(mlp.up_proj.weight.data, base_up, dim=1)
    # down_proj: intermediate dim is columns → dim=0
    down_delta = _delta_norm(mlp.down_proj.weight.data, base_down, dim=0)

    weights = _normalized_weights(parameters)
    return _combine(gate_delta, up_delta, down_delta, weights)


@register("sft_delta_magnitude")
def sft_delta_magnitude(
    mlp: nn.Module,
    parameters: Optional[MethodConfig] = None,
    base_gate: Optional[torch.Tensor] = None,
    base_up: Optional[torch.Tensor] = None,
    base_down: Optional[torch.Tensor] = None,
    **_,
) -> torch.Tensor:
    """Hybrid: geometric mean of SFT-delta and weight-magnitude importance.

    A neuron that changed a lot *and* has large weight magnitude is the
    strongest "keep" signal.  A neuron that neither changed nor has large
    magnitude is the safest to prune.
    """
    if base_gate is None or base_up is None or base_down is None:
        raise ValueError(
            "sft_delta_magnitude scorer requires base_gate/base_up/base_down. "
            "Pass --base_model_path."
        )

    delta_score = sft_delta(
        mlp, parameters=parameters,
        base_gate=base_gate, base_up=base_up, base_down=base_down,
    )
    mag_score = magnitude_l2(mlp, parameters=parameters)

    eps = 1e-8
    d_norm = delta_score / (delta_score.max() + eps)
    m_norm = mag_score / (mag_score.max() + eps)
    # Geometric mean: sqrt(d * m).  Zero if either is zero.
    return torch.sqrt(d_norm * m_norm)