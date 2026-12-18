"""Generic Mixture-of-Experts (MoE) layer discovery.

Locates MoE blocks across major architectures without hard-coding model names:
  * 3D fused experts (transformers 5.x): Inkling2Loop, Qwen3Moe, Qwen3.5Moe, Mixtral
  * ModuleList experts: DeepSeek-V2/V3, BailingMoe, OLMoE, Mixtral (legacy)

Explicitly targets decoder stacks containing sparse MoE blocks so multimodal
vision encoders (dense ViT MLPs) are never misidentified as the language decoder.
"""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


class MoEExpertsKind(str, Enum):
    FUSED_3D = "fused_3d"
    MODULE_LIST = "module_list"


_LAYER_LIST_ATTRS = ("layers", "h", "blocks")
_MOE_BLOCK_ATTRS = ("mlp", "block_sparse_moe", "feed_forward", "ffn", "moe")
_ROUTER_ATTRS = ("gate", "router")
_EXPERTS_ATTRS = ("experts",)
_ROUTER_BIAS_ATTRS = ("e_score_correction_bias", "bias")
_EXPERT_COUNT_CONFIG_ATTRS = (
    "n_routed_experts",
    "num_local_experts",
    "num_experts",
    "moe_num_experts",
)


@dataclass
class ResolvedMoELayer:
    """Unified handle for inspecting, hooking, and pruning one MoE layer."""

    layer_idx: int
    layer_module: nn.Module
    moe_block: nn.Module
    moe_attr: str
    router: nn.Module
    router_attr: str
    experts: nn.Module
    experts_attr: str
    kind: MoEExpertsKind
    num_experts: int
    top_k: int
    router_bias_attr: Optional[str] = None

    def get_router_weight(self) -> torch.Tensor:
        w = getattr(self.router, "weight", None)
        if w is None:
            raise AttributeError(f"Router {self.router_attr} on layer {self.layer_idx} has no weight")
        return w.data

    def get_router_bias(self) -> Optional[torch.Tensor]:
        if self.router_bias_attr is None:
            return None
        b = getattr(self.router, self.router_bias_attr, None)
        return b.data if b is not None else None


def _detect_router_bias_attr(router: nn.Module) -> Optional[str]:
    for attr in _ROUTER_BIAS_ATTRS:
        val = getattr(router, attr, None)
        if isinstance(val, torch.Tensor):
            return attr
    return None


def _detect_experts_kind(experts: nn.Module) -> Optional[Tuple[MoEExpertsKind, int]]:
    if isinstance(experts, nn.ModuleList) and len(experts) > 1:
        return MoEExpertsKind.MODULE_LIST, len(experts)

    gate_up = getattr(experts, "gate_up_proj", None)
    down = getattr(experts, "down_proj", None)
    if (
        isinstance(gate_up, torch.Tensor)
        and isinstance(down, torch.Tensor)
        and gate_up.ndim == 3
        and down.ndim == 3
        and gate_up.shape[0] == down.shape[0]
        and gate_up.shape[0] > 1
    ):
        return MoEExpertsKind.FUSED_3D, int(gate_up.shape[0])

    # Alternate 3D naming (w13_weight / w2_weight or w1 / w2 / w3)
    w13 = getattr(experts, "w13_weight", None)
    w2 = getattr(experts, "w2_weight", None)
    if (
        isinstance(w13, torch.Tensor)
        and isinstance(w2, torch.Tensor)
        and w13.ndim == 3
        and w2.ndim == 3
        and w13.shape[0] == w2.shape[0]
        and w13.shape[0] > 1
    ):
        return MoEExpertsKind.FUSED_3D, int(w13.shape[0])

    return None


def _resolve_moe_in_layer(layer: nn.Module, layer_idx: int) -> Optional[ResolvedMoELayer]:
    for moe_attr in _MOE_BLOCK_ATTRS:
        moe_block = getattr(layer, moe_attr, None)
        if moe_block is None:
            continue

        router = None
        router_attr = ""
        for r_attr in _ROUTER_ATTRS:
            cand = getattr(moe_block, r_attr, None)
            if cand is not None and isinstance(getattr(cand, "weight", None), torch.Tensor):
                router = cand
                router_attr = r_attr
                break
        if router is None:
            continue

        experts = None
        experts_attr = ""
        detected = None
        for e_attr in _EXPERTS_ATTRS:
            cand = getattr(moe_block, e_attr, None)
            if cand is None:
                continue
            detected = _detect_experts_kind(cand)
            if detected is not None:
                experts = cand
                experts_attr = e_attr
                break
        if experts is None or detected is None:
            continue

        kind, num_experts = detected
        top_k = int(
            getattr(router, "top_k", None)
            or getattr(moe_block, "top_k", None)
            or getattr(moe_block, "num_experts_per_tok", None)
            or 1
        )
        return ResolvedMoELayer(
            layer_idx=layer_idx,
            layer_module=layer,
            moe_block=moe_block,
            moe_attr=moe_attr,
            router=router,
            router_attr=router_attr,
            experts=experts,
            experts_attr=experts_attr,
            kind=kind,
            num_experts=num_experts,
            top_k=top_k,
            router_bias_attr=_detect_router_bias_attr(router),
        )
    return None


def find_moe_layers(model: nn.Module) -> List[ResolvedMoELayer]:
    """Locate all sparse MoE layers in the primary decoder stack of ``model``."""
    best: List[ResolvedMoELayer] = []
    seen_list_ids = set()

    for _, mod in model.named_modules():
        for attr in _LAYER_LIST_ATTRS:
            layers = getattr(mod, attr, None)
            if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
                continue
            if id(layers) in seen_list_ids:
                continue
            seen_list_ids.add(id(layers))

            resolved: List[ResolvedMoELayer] = []
            for idx, layer in enumerate(layers):
                item = _resolve_moe_in_layer(layer, idx)
                if item is not None:
                    resolved.append(item)
            if len(resolved) > len(best):
                best = resolved

    if not best:
        raise ValueError(
            "Could not locate any sparse MoE layers (router + experts) in the model."
        )
    return best


def update_config_num_experts(model: nn.Module, new_num_experts: int) -> None:
    """Update routed expert count attributes on ``model.config`` and ``text_config``."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return

    targets = [cfg]
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None:
        targets.append(text_cfg)

    for target in targets:
        for attr in _EXPERT_COUNT_CONFIG_ATTRS:
            if hasattr(target, attr):
                setattr(target, attr, new_num_experts)
