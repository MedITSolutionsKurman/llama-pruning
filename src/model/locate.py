"""Generic decoder-layer locator.

Locates the language-model decoder stack across architectures:
  * Llama / Mistral / Qwen2 / Gemma / SmolLM:  model.model.layers
  * Qwen3.5 / VLM multimodal wrappers:         model.model.language_model.layers
  * GPT-2 / GPT-J / Falcon / BLOOM:            model.transformer.h
  * MPT / OLMo / custom:                       model.*.blocks
"""

from dataclasses import dataclass
from typing import List, Optional

import torch.nn as nn

from src.model.module_spec import MLPSpec, ModuleSpecResolver, build_spec_from_layer


_LAYER_LIST_ATTRS = ("layers", "h", "blocks")
_FINAL_NORM_ATTRS = ("norm", "ln_f", "final_layer_norm", "norm_f")
_INPUT_NORM_ATTRS = (
    "input_layernorm",
    "ln_1",
    "attention_norm",
    "self_attn_layer_norm",
    "norm1",
)
_INTERMEDIATE_SIZE_CONFIG_ATTRS = ("intermediate_size", "ffn_dim", "n_inner", "d_ff")


@dataclass
class DecoderLocation:
    parent: nn.Module
    layers: nn.ModuleList
    norm: Optional[nn.Module]
    path: str
    mlp_spec: Optional[MLPSpec] = None


def _has_prunable_mlp(layer: nn.Module) -> bool:
    try:
        ModuleSpecResolver().resolve_mlp(layer)
        return True
    except (ValueError, AttributeError):
        return False


def find_input_layernorm(layer: nn.Module) -> Optional[nn.Module]:
    """Find the pre-attention input LayerNorm/RMSNorm on a decoder layer."""
    for attr in _INPUT_NORM_ATTRS:
        mod = getattr(layer, attr, None)
        if mod is not None and hasattr(mod, "weight") and mod.weight is not None:
            return mod
    return None


def update_config_intermediate_size(model: nn.Module, new_intermediate_size: int) -> None:
    """Update the intermediate MLP width in model.config (or nested text_config)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return
    text_cfg = getattr(cfg, "text_config", None)
    target = text_cfg if text_cfg is not None else cfg
    for attr in _INTERMEDIATE_SIZE_CONFIG_ATTRS:
        if hasattr(target, attr):
            setattr(target, attr, new_intermediate_size)
            return
    target.intermediate_size = new_intermediate_size


def find_decoder(model: nn.Module) -> DecoderLocation:
    """Locate the language-model decoder stack inside ``model``."""
    candidates: List[DecoderLocation] = []

    for name, mod in model.named_modules():
        for attr in _LAYER_LIST_ATTRS:
            layers = getattr(mod, attr, None)
            if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
                continue
            if not _has_prunable_mlp(layers[0]):
                continue

            norm = None
            for norm_attr in _FINAL_NORM_ATTRS:
                candidate_norm = getattr(mod, norm_attr, None)
                if candidate_norm is not None:
                    norm = candidate_norm
                    break

            mlp_spec = build_spec_from_layer(layers[0])
            candidates.append(
                DecoderLocation(
                    parent=mod,
                    layers=layers,
                    norm=norm,
                    path=f"{name}.{attr}" if name else attr,
                    mlp_spec=mlp_spec,
                )
            )

    if not candidates:
        raise ValueError(
            "Could not locate a decoder layer stack with a supported MLP "
            "(gated separate, fused gate_up, or 2-layer FFN) in the model."
        )

    return max(candidates, key=lambda c: len(c.layers))
