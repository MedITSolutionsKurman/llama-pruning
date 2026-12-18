from typing import Dict, List

import torch
import torch.nn as nn

from src.calibration.stats import CalibrationStats, ProjStats
from src.model.locate import find_decoder
from src.model.module_spec import ModuleSpecResolver


# Canonical projection keys used in the stats dict.
_PROJ_KEYS = ("gate_proj", "up_proj", "down_proj")


# Hooks that capture the per-input-column L2 statistics required by data-aware
# pruning scorers (Wanda, Taylor). One forward pre-hook per MLP projection.
#
# Uses ModuleSpecResolver to find the gate/up/down projections structurally
# instead of hard-coding ``layer.mlp.gate_proj``.
class CalibrationHooks:
    def __init__(self, collect_grads: bool = False, resolver: Optional[ModuleSpecResolver] = None):
        self.collect_grads = collect_grads
        self.resolver = resolver or ModuleSpecResolver()
        self.stats = CalibrationStats()
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        # Module -> (layer_idx, proj_key) for grad accumulation lookup.
        self._module_to_key: Dict[int, tuple] = {}

    # ----- registration -----
    def register(self, model: nn.Module) -> None:
        decoder = find_decoder(model)
        # Use the discovered mlp_spec if available
        if decoder.mlp_spec:
            self.resolver = ModuleSpecResolver(decoder.mlp_spec)
        for layer_idx, layer in enumerate(decoder.layers):
            projs = self.resolver.resolve_all(layer)
            self.stats.layers.setdefault(layer_idx, {})
            for proj_key in _PROJ_KEYS:
                proj: nn.Linear = projs[proj_key]
                in_features = proj.in_features
                self.stats.layers[layer_idx][proj_key] = ProjStats(
                    input_col_sq_sum=torch.zeros(
                        in_features, dtype=torch.float32, device="cpu"
                    ),
                    n_tokens=0,
                    weight_grad_sq_sum=None,
                )
                self._module_to_key[id(proj)] = (layer_idx, proj_key)
                handle = proj.register_forward_pre_hook(self._make_pre_hook(layer_idx, proj_key))
                self._handles.append(handle)

    # ----- forward pre-hook -----
    def _make_pre_hook(self, layer_idx: int, proj_key: str):
        def pre_hook(module: nn.Linear, inputs):
            # inputs is a tuple — input[0] is the activation entering the linear.
            x = inputs[0]
            if x is None:
                return
            # Flatten everything except the feature dim, then sum x**2 per col.
            with torch.no_grad():
                flat = x.detach()
                if flat.dim() > 2:
                    flat = flat.reshape(-1, flat.size(-1))
                col_sq = flat.float().pow(2).sum(dim=0).cpu()
                s = self.stats.layers[layer_idx][proj_key]
                s.input_col_sq_sum += col_sq
                s.n_tokens += flat.size(0)
        return pre_hook

    # ----- gradient accumulation -----
    def accumulate_grads(self, model: nn.Module) -> None:
        """Call after loss.backward(); accumulates W.grad ** 2 into stats.

        Call this *between* batches, before zeroing grads. Safe to call even
        when collect_grads=False (becomes a no-op)."""
        if not self.collect_grads:
            return
        decoder = find_decoder(model)
        if decoder.mlp_spec:
            self.resolver = ModuleSpecResolver(decoder.mlp_spec)
        for layer_idx, layer in enumerate(decoder.layers):
            projs = self.resolver.resolve_all(layer)
            for proj_key in _PROJ_KEYS:
                proj: nn.Linear = projs[proj_key]
                if proj.weight.grad is None:
                    continue
                with torch.no_grad():
                    g_sq = proj.weight.grad.detach().float().pow(2).cpu()
                    s = self.stats.layers[layer_idx][proj_key]
                    if s.weight_grad_sq_sum is None:
                        s.weight_grad_sq_sum = g_sq
                    else:
                        s.weight_grad_sq_sum += g_sq

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._module_to_key.clear()