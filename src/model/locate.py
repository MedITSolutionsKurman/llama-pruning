"""Generic decoder-layer locator.

Different model families nest the language-model decoder under different
attribute paths:

  * Llama / Mistral / Qwen2 / Olmicro:  model.model.layers
  * Qwen3.5 (multimodal):               model.model.language_model.layers
  * VLM variants:                       model.language_model.layers

The pruning pipeline only cares about: where is the ModuleList of decoder
blocks (each with a gated MLP — gate/up/down projections) and where is the
matching final RMSNorm. `find_decoder(model)` walks the module tree and
returns the parent that owns both.

The MLP detection is now *structural*: instead of hard-coding
``layer.mlp.gate_proj``, we use ``ModuleSpecResolver`` to find the MLP
container and its projections by name candidates + weight-shape matching.
This supports Llama-style (mlp.gate_proj), BrainCell-style (ffn.gate_up),
and any other naming convention.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch.nn as nn

from src.model.module_spec import ModuleSpecResolver, MLPSpec


@dataclass
class DecoderLocation:
    parent: nn.Module          # owns .layers (and usually .norm)
    layers: nn.ModuleList      # the decoder blocks
    norm: Optional[nn.Module]  # final RMSNorm, if present
    path: str                  # dotted path from the root, e.g. "model.language_model"
    mlp_spec: Optional[MLPSpec] = None  # discovered MLP naming for this model


def _has_gated_mlp(layer: nn.Module, resolver: Optional[ModuleSpecResolver] = None) -> bool:
    """Check if a layer has a gated MLP (gate/up/down projections).

    Uses the resolver to find the MLP container and projections by name
    candidates + structural shape matching, rather than hard-coded names.
    """
    if resolver is None:
        resolver = ModuleSpecResolver(MLPSpec(
            container_names=["mlp", "ffn", "feed_forward", "linear_attn"],
            gate=type(resolver.spec.gate if resolver else MLPSpec().gate)(
                names=["gate_proj", "gate_up", "w1", "c_fc", "in_proj"],
                neuron_dim=1,
            ),
            up=type(resolver.spec.up if resolver else MLPSpec().up)(
                names=["up_proj", "gate_up", "w3", "c_fc", "in_proj"],
                neuron_dim=1,
            ),
            down=type(resolver.spec.down if resolver else MLPSpec().down)(
                names=["down_proj", "down", "w2", "c_proj", "out_proj"],
                neuron_dim=0,
            ),
        ))
    try:
        projs = resolver.resolve_all(layer)
        # Validate: we need at least gate and down to do structured pruning
        return projs["gate_proj"] is not None and projs["down_proj"] is not None
    except (ValueError, AttributeError):
        return False


def find_decoder(model: nn.Module) -> DecoderLocation:
    """Locate the (likely) language-model decoder inside `model`.

    Returns the deepest matching candidate by layer count. Uses structural
    MLP detection (via ``ModuleSpecResolver``) instead of hard-coded names.
    """
    candidates: List[DecoderLocation] = []

    for name, mod in model.named_modules():
        layers = getattr(mod, "layers", None)
        if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
            continue

        # Try to resolve the MLP in the first layer
        resolver = ModuleSpecResolver()
        if not _has_gated_mlp(layers[0], resolver):
            continue

        norm = getattr(mod, "norm", None)

        # Auto-discover the MLP spec from the first layer
        try:
            from src.model.module_spec import build_spec_for_model
            mlp_spec = build_spec_for_model(model)
        except Exception:
            mlp_spec = None

        candidates.append(DecoderLocation(
            parent=mod, layers=layers, norm=norm, path=name, mlp_spec=mlp_spec
        ))

    if not candidates:
        raise ValueError(
            "Could not locate a decoder layer stack with gated MLP "
            "(gate/up/down projections) in the model."
        )

    return max(candidates, key=lambda c: len(c.layers))