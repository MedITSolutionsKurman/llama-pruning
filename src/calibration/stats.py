from dataclasses import dataclass, field
from typing import Dict, Optional

import torch


@dataclass
class ProjStats:
    """Running calibration statistics for one MLP projection."""

    # Sum of x**2 across all valid (non-padded) calibration tokens, per input col.
    # Shape: [in_features].
    input_col_sq_sum: torch.Tensor
    # Number of valid token positions accumulated.
    n_tokens: int = 0
    # Accumulated sum of (W.grad)**2 across calibration batches (for legacy taylor).
    # Shape: [out_features, in_features].
    weight_grad_sq_sum: Optional[torch.Tensor] = None
    # Activation Gram matrix Z^T Z accumulated on down_proj input (for OBS / Ridge).
    # Shape: [in_features, in_features].
    input_gram: Optional[torch.Tensor] = None
    # Accumulated sum of |z * dL/dz| across valid tokens (for 1D taylor_act).
    # Shape: [in_features].
    act_grad_abs_sum: Optional[torch.Tensor] = None

    def input_l2(self) -> torch.Tensor:
        """L2 norm of each input column across valid calibration tokens."""
        return torch.sqrt(self.input_col_sq_sum.clamp_min(0.0))

    def input_rms(self) -> torch.Tensor:
        """Root-mean-square per input column (token-count normalized)."""
        if self.n_tokens == 0:
            return torch.zeros_like(self.input_col_sq_sum)
        return torch.sqrt(self.input_col_sq_sum.clamp_min(0.0) / self.n_tokens)

    def grad_row_l2(self) -> Optional[torch.Tensor]:
        if self.weight_grad_sq_sum is None:
            return None
        return torch.sqrt(self.weight_grad_sq_sum.sum(dim=1).clamp_min(0.0))

    def grad_col_l2(self) -> Optional[torch.Tensor]:
        if self.weight_grad_sq_sum is None:
            return None
        return torch.sqrt(self.weight_grad_sq_sum.sum(dim=0).clamp_min(0.0))


@dataclass
class CalibrationStats:
    layers: Dict[int, Dict[str, ProjStats]] = field(default_factory=dict)
    # Optional per-layer Block Influence diagnostic: 1 - E[cos(h_in, h_out)].
    block_influence: Dict[int, float] = field(default_factory=dict)

    def get(self, layer_idx: int, proj: str) -> ProjStats:
        return self.layers[layer_idx][proj]

    def has_grads(self) -> bool:
        for projs in self.layers.values():
            for s in projs.values():
                if s.weight_grad_sq_sum is not None:
                    return True
        return False

    def has_gram(self, layer_idx: int) -> bool:
        projs = self.layers.get(layer_idx, {})
        down = projs.get("down_proj")
        return down is not None and down.input_gram is not None
