from dataclasses import dataclass, field
from typing import Dict, Optional

import torch


# Per-projection (gate/up/down of a single MLP layer) running statistics
# captured during the calibration forward pass.
@dataclass
class ProjStats:
    # Sum of x**2 across all calibration tokens, per input column.
    # Shape: [in_features].
    input_col_sq_sum: torch.Tensor
    # Number of token positions accumulated into input_col_sq_sum.
    n_tokens: int = 0
    # Accumulated sum of (W.grad)**2 across calibration batches. Optional —
    # only populated when calibration runs with gradients enabled.
    # Shape: [out_features, in_features].
    weight_grad_sq_sum: Optional[torch.Tensor] = None

    def input_l2(self) -> torch.Tensor:
        """L2 norm of each input column across calibration tokens."""
        return torch.sqrt(self.input_col_sq_sum.clamp_min(0.0))

    def input_rms(self) -> torch.Tensor:
        """Root-mean-square per input column (token-count normalized)."""
        if self.n_tokens == 0:
            return torch.zeros_like(self.input_col_sq_sum)
        return torch.sqrt(self.input_col_sq_sum.clamp_min(0.0) / self.n_tokens)

    def grad_row_l2(self) -> Optional[torch.Tensor]:
        """L2 norm per output row of the accumulated W.grad squared."""
        if self.weight_grad_sq_sum is None:
            return None
        return torch.sqrt(self.weight_grad_sq_sum.sum(dim=1).clamp_min(0.0))

    def grad_col_l2(self) -> Optional[torch.Tensor]:
        """L2 norm per input column of the accumulated W.grad squared."""
        if self.weight_grad_sq_sum is None:
            return None
        return torch.sqrt(self.weight_grad_sq_sum.sum(dim=0).clamp_min(0.0))


# Container holding ProjStats per (layer index, projection name).
@dataclass
class CalibrationStats:
    layers: Dict[int, Dict[str, ProjStats]] = field(default_factory=dict)

    def get(self, layer_idx: int, proj: str) -> ProjStats:
        return self.layers[layer_idx][proj]

    def has_grads(self) -> bool:
        for projs in self.layers.values():
            for s in projs.values():
                if s.weight_grad_sq_sum is not None:
                    return True
        return False
