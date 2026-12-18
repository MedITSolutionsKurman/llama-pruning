from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.calibration.stats import CalibrationStats, ProjStats
from src.model.locate import find_decoder
from src.model.module_spec import MLPArchitecture, ModuleSpecResolver, ResolvedMLP


class StopAfterLayerException(Exception):
    """Internal control-flow signal to abort forward pass once target layer finishes."""


class CalibrationHooks:
    """Captures padding-masked activation statistics, optional down_proj Gram
    matrices (Z^T Z), optional weight or 1D activation-Taylor gradients, and
    per-layer Block Influence diagnostics.
    """

    def __init__(
        self,
        collect_grads: bool = False,
        collect_gram: bool = False,
        collect_act_grads: bool = False,
        collect_block_influence: bool = False,
        layer_indices: Optional[Sequence[int]] = None,
        stop_after_layer: Optional[int] = None,
        resolver: Optional[ModuleSpecResolver] = None,
    ):
        self.collect_grads = collect_grads
        self.collect_gram = collect_gram
        self.collect_act_grads = collect_act_grads
        self.collect_block_influence = collect_block_influence
        self.layer_indices = set(layer_indices) if layer_indices is not None else None
        self.stop_after_layer = stop_after_layer
        self.resolver = resolver or ModuleSpecResolver()

        self.stats = CalibrationStats()
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._resolved_layers: Dict[int, ResolvedMLP] = {}
        self._current_mask: Optional[torch.Tensor] = None
        self._bi_cos_sum: Dict[int, float] = {}
        self._bi_count: Dict[int, int] = {}

    def set_attention_mask(self, mask: Optional[torch.Tensor]) -> None:
        self._current_mask = mask

    def register(self, model: nn.Module) -> None:
        decoder = find_decoder(model)
        if decoder.mlp_spec:
            self.resolver = ModuleSpecResolver(decoder.mlp_spec)

        for layer_idx, layer in enumerate(decoder.layers):
            if self.layer_indices is not None and layer_idx not in self.layer_indices:
                continue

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
                    self._init_proj_stat(layer_idx, key, mod.in_features, mod.weight.device)
                    self._handles.append(
                        mod.register_forward_pre_hook(
                            self._make_pre_hook(layer_idx, (key,), is_down=(key == "down_proj"))
                        )
                    )
            elif resolved.architecture == MLPArchitecture.GATED_FUSED:
                assert resolved.gate_up_proj is not None
                self._init_proj_stat(layer_idx, "gate_proj", resolved.gate_up_proj.in_features, resolved.gate_up_proj.weight.device)
                self._init_proj_stat(layer_idx, "up_proj", resolved.gate_up_proj.in_features, resolved.gate_up_proj.weight.device)
                self._init_proj_stat(layer_idx, "down_proj", resolved.down_proj.in_features, resolved.down_proj.weight.device)
                self._handles.append(
                    resolved.gate_up_proj.register_forward_pre_hook(
                        self._make_pre_hook(layer_idx, ("gate_proj", "up_proj"), is_down=False)
                    )
                )
                self._handles.append(
                    resolved.down_proj.register_forward_pre_hook(
                        self._make_pre_hook(layer_idx, ("down_proj",), is_down=True)
                    )
                )
            else:
                assert resolved.up_proj is not None
                self._init_proj_stat(layer_idx, "up_proj", resolved.up_proj.in_features, resolved.up_proj.weight.device)
                self._init_proj_stat(layer_idx, "down_proj", resolved.down_proj.in_features, resolved.down_proj.weight.device)
                self._handles.append(
                    resolved.up_proj.register_forward_pre_hook(
                        self._make_pre_hook(layer_idx, ("up_proj",), is_down=False)
                    )
                )
                self._handles.append(
                    resolved.down_proj.register_forward_pre_hook(
                        self._make_pre_hook(layer_idx, ("down_proj",), is_down=True)
                    )
                )

            if self.collect_block_influence:
                self._bi_cos_sum[layer_idx] = 0.0
                self._bi_count[layer_idx] = 0
                self._handles.append(
                    layer.register_forward_hook(self._make_bi_hook(layer_idx))
                )

            if self.stop_after_layer is not None and layer_idx == self.stop_after_layer:
                self._handles.append(layer.register_forward_hook(self._stop_hook))

    def _init_proj_stat(
        self,
        layer_idx: int,
        proj_key: str,
        in_features: int,
        proj_device: Optional[torch.device] = None,
    ) -> None:
        gram = None
        act_grad = None
        if proj_key == "down_proj":
            if self.collect_gram:
                gram_device: torch.device | str = "cpu"
                # Keep Gram on GPU during single-layer sequential calibration to avoid
                # transferring [I, I] across PCIe on every calibration batch (~10x faster).
                if (
                    self.layer_indices is not None
                    and len(self.layer_indices) == 1
                    and proj_device is not None
                    and proj_device.type == "cuda"
                ):
                    try:
                        free_bytes, _ = torch.cuda.mem_get_info(proj_device)
                        if free_bytes > in_features * in_features * 4 * 3:
                            gram_device = proj_device
                    except Exception:
                        pass
                gram = torch.zeros(
                    (in_features, in_features), dtype=torch.float32, device=gram_device
                )
            if self.collect_act_grads:
                act_grad = torch.zeros(in_features, dtype=torch.float32, device="cpu")

        self.stats.layers[layer_idx][proj_key] = ProjStats(
            input_col_sq_sum=torch.zeros(in_features, dtype=torch.float32, device="cpu"),
            n_tokens=0,
            weight_grad_sq_sum=None,
            input_gram=gram,
            act_grad_abs_sum=act_grad,
        )

    def _select_valid_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3 and self._current_mask is not None:
            mask = self._current_mask
            if mask.shape[:2] == x.shape[:2]:
                valid = mask.to(device=x.device).bool()
                return x[valid]
        if x.dim() > 2:
            return x.reshape(-1, x.size(-1))
        return x

    def _make_pre_hook(self, layer_idx: int, proj_keys: tuple, is_down: bool):
        def pre_hook(module: nn.Linear, inputs):
            x = inputs[0]
            if x is None:
                return
            with torch.no_grad():
                flat = self._select_valid_tokens(x.detach())
                if flat.numel() > 0:
                    flat_f = flat.float()
                    col_sq = flat_f.pow(2).sum(dim=0).cpu()
                    n_tok = flat_f.size(0)
                    for proj_key in proj_keys:
                        s = self.stats.layers[layer_idx][proj_key]
                        s.input_col_sq_sum += col_sq
                        s.n_tokens += n_tok
                    if is_down and self.collect_gram:
                        s_down = self.stats.layers[layer_idx]["down_proj"]
                        assert s_down.input_gram is not None
                        gram_batch = flat_f.t() @ flat_f
                        s_down.input_gram += gram_batch.to(s_down.input_gram.device)

            if is_down and self.collect_act_grads and x.requires_grad:
                mask_snapshot = self._current_mask
                x_detached = x.detach()

                def _grad_cb(grad: torch.Tensor) -> None:
                    with torch.no_grad():
                        if (
                            x_detached.dim() == 3
                            and mask_snapshot is not None
                            and mask_snapshot.shape[:2] == x_detached.shape[:2]
                        ):
                            valid = mask_snapshot.to(device=grad.device).bool()
                            z_val = x_detached[valid].float()
                            g_val = grad.detach()[valid].float()
                        else:
                            z_val = x_detached.reshape(-1, x_detached.size(-1)).float()
                            g_val = grad.detach().reshape(-1, grad.size(-1)).float()
                        if z_val.numel() == 0:
                            return
                        s_down = self.stats.layers[layer_idx]["down_proj"]
                        assert s_down.act_grad_abs_sum is not None
                        s_down.act_grad_abs_sum += (z_val * g_val).abs().sum(dim=0).cpu()

                x.register_hook(_grad_cb)

        return pre_hook

    def _make_bi_hook(self, layer_idx: int):
        def bi_hook(module: nn.Module, inputs, output):
            if not inputs or inputs[0] is None:
                return
            h_in = inputs[0]
            h_out = output[0] if isinstance(output, tuple) else output
            if not isinstance(h_in, torch.Tensor) or not isinstance(h_out, torch.Tensor):
                return
            if h_in.shape != h_out.shape:
                return
            with torch.no_grad():
                v_in = self._select_valid_tokens(h_in.detach()).float()
                v_out = self._select_valid_tokens(h_out.detach()).float()
                if v_in.numel() == 0:
                    return
                cos = F.cosine_similarity(v_in, v_out, dim=-1)
                self._bi_cos_sum[layer_idx] += float(cos.sum().item())
                self._bi_count[layer_idx] += int(cos.numel())

        return bi_hook

    @staticmethod
    def _stop_hook(module: nn.Module, inputs, output):
        raise StopAfterLayerException()

    def finalize_block_influence(self) -> None:
        for layer_idx, count in self._bi_count.items():
            if count > 0:
                self.stats.block_influence[layer_idx] = 1.0 - (
                    self._bi_cos_sum[layer_idx] / count
                )

    def accumulate_grads(self, model: nn.Module) -> None:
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
        self.finalize_block_influence()
        # Move any GPU-accumulated Gram matrices to CPU once on hook teardown.
        for projs in self.stats.layers.values():
            down = projs.get("down_proj")
            if down is not None and down.input_gram is not None and down.input_gram.device.type != "cpu":
                down.input_gram = down.input_gram.cpu()
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._resolved_layers.clear()
        self._current_mask = None
