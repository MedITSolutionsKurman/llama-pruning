from typing import Dict, List, Optional

import torch
import torch.nn as nn

from src.calibration.stats import CalibrationStats, ProjStats
from src.model.locate import find_decoder
from src.model.module_spec import MLPArchitecture, ModuleSpecResolver, ResolvedMLP


class CalibrationHooks:
    """Captures padding-masked activation statistics (and optionally gradients)
    for every resolved MLP projection across all supported MLP topologies.
    """

    def __init__(
        self,
        collect_grads: bool = False,
        resolver: Optional[ModuleSpecResolver] = None,
    ):
        self.collect_grads = collect_grads
        self.resolver = resolver or ModuleSpecResolver()
        self.stats = CalibrationStats()
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._resolved_layers: Dict[int, ResolvedMLP] = {}
        self._current_mask: Optional[torch.Tensor] = None

    def set_attention_mask(self, mask: Optional[torch.Tensor]) -> None:
        """Set the current batch's attention_mask so pad tokens are excluded."""
        self._current_mask = mask

    def register(self, model: nn.Module) -> None:
        decoder = find_decoder(model)
        if decoder.mlp_spec:
            self.resolver = ModuleSpecResolver(decoder.mlp_spec)

        for layer_idx, layer in enumerate(decoder.layers):
            resolved = self.resolver.resolve_mlp(layer)
            self._resolved_layers[layer_idx] = resolved
            self.stats.layers.setdefault(layer_idx, {})

            if resolved.architecture == MLPArchitecture.GATED_SEPARATE:
                assert resolved.gate_proj is not None and resolved.up_proj is not None
                for key, mod in (
                    ("gate_proj", resolved.gate_proj),
                    ("up_proj", resolved.up_proj),
                    ("down_proj", resolved.down_proj),
                ):
                    self._init_proj_stat(layer_idx, key, mod.in_features)
                    self._handles.append(
                        mod.register_forward_pre_hook(
                            self._make_pre_hook(layer_idx, (key,))
                        )
                    )
            elif resolved.architecture == MLPArchitecture.GATED_FUSED:
                assert resolved.gate_up_proj is not None
                self._init_proj_stat(layer_idx, "gate_proj", resolved.gate_up_proj.in_features)
                self._init_proj_stat(layer_idx, "up_proj", resolved.gate_up_proj.in_features)
                self._init_proj_stat(layer_idx, "down_proj", resolved.down_proj.in_features)
                self._handles.append(
                    resolved.gate_up_proj.register_forward_pre_hook(
                        self._make_pre_hook(layer_idx, ("gate_proj", "up_proj"))
                    )
                )
                self._handles.append(
                    resolved.down_proj.register_forward_pre_hook(
                        self._make_pre_hook(layer_idx, ("down_proj",))
                    )
                )
            else:
                assert resolved.up_proj is not None
                self._init_proj_stat(layer_idx, "up_proj", resolved.up_proj.in_features)
                self._init_proj_stat(layer_idx, "down_proj", resolved.down_proj.in_features)
                self._handles.append(
                    resolved.up_proj.register_forward_pre_hook(
                        self._make_pre_hook(layer_idx, ("up_proj",))
                    )
                )
                self._handles.append(
                    resolved.down_proj.register_forward_pre_hook(
                        self._make_pre_hook(layer_idx, ("down_proj",))
                    )
                )

    def _init_proj_stat(self, layer_idx: int, proj_key: str, in_features: int) -> None:
        self.stats.layers[layer_idx][proj_key] = ProjStats(
            input_col_sq_sum=torch.zeros(in_features, dtype=torch.float32, device="cpu"),
            n_tokens=0,
            weight_grad_sq_sum=None,
        )

    def _select_valid_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten batch/seq dims and exclude padded positions using attention_mask."""
        if x.dim() == 3 and self._current_mask is not None:
            mask = self._current_mask
            if mask.shape[:2] == x.shape[:2]:
                valid = mask.to(device=x.device).bool()
                return x[valid]
        if x.dim() > 2:
            return x.reshape(-1, x.size(-1))
        return x

    def _make_pre_hook(self, layer_idx: int, proj_keys: tuple):
        def pre_hook(module: nn.Linear, inputs):
            x = inputs[0]
            if x is None:
                return
            with torch.no_grad():
                flat = self._select_valid_tokens(x.detach())
                if flat.numel() == 0:
                    return
                col_sq = flat.float().pow(2).sum(dim=0).cpu()
                n_tok = flat.size(0)
                for proj_key in proj_keys:
                    s = self.stats.layers[layer_idx][proj_key]
                    s.input_col_sq_sum += col_sq
                    s.n_tokens += n_tok

        return pre_hook

    def accumulate_grads(self, model: nn.Module) -> None:
        """Accumulate W.grad**2 into stats after loss.backward()."""
        if not self.collect_grads:
            return
        for layer_idx, resolved in self._resolved_layers.items():
            if resolved.architecture == MLPArchitecture.GATED_SEPARATE:
                assert resolved.gate_proj is not None and resolved.up_proj is not None
                pairs = (
                    ("gate_proj", resolved.gate_proj.weight.grad),
                    ("up_proj", resolved.up_proj.weight.grad),
                    ("down_proj", resolved.down_proj.weight.grad),
                )
            elif resolved.architecture == MLPArchitecture.GATED_FUSED:
                assert resolved.gate_up_proj is not None
                gu_grad = resolved.gate_up_proj.weight.grad
                inter = resolved.intermediate_size
                pairs = (
                    ("gate_proj", gu_grad[:inter] if gu_grad is not None else None),
                    ("up_proj", gu_grad[inter:] if gu_grad is not None else None),
                    ("down_proj", resolved.down_proj.weight.grad),
                )
            else:
                assert resolved.up_proj is not None
                pairs = (
                    ("up_proj", resolved.up_proj.weight.grad),
                    ("down_proj", resolved.down_proj.weight.grad),
                )

            for proj_key, grad in pairs:
                if grad is None:
                    continue
                with torch.no_grad():
                    g_sq = grad.detach().float().pow(2).cpu()
                    s = self.stats.layers[layer_idx][proj_key]
                    if s.weight_grad_sq_sum is None:
                        s.weight_grad_sq_sum = g_sq
                    else:
                        s.weight_grad_sq_sum += g_sq

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._resolved_layers.clear()
        self._current_mask = None
