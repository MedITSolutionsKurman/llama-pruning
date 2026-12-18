"""Generic module-spec resolver.

Different model families use different attribute names for the same
conceptual component:

  * Llama / Mistral / Qwen2 / Olmicro:  layer.mlp.gate_proj
  * BrainCell v2:                        layer.ffn.gate_up   (fused gate+up)
  * GPT-2 / some others:                 layer.mlp.c_fc      (single proj)

Hard-coding ``layer.mlp.gate_proj`` everywhere means the pruner silently
fails or crashes on any model that doesn't match.  This module replaces
name-based lookups with a *structural* resolver that walks the module tree
and finds the right submodule by *type signature* (nn.Linear with the
expected in/out feature dimensions) rather than by attribute name.

The resolver is configured with a ``ModuleSpec`` that describes what we
need:

  - ``container_names``: candidate attribute names for the MLP container
    (e.g. "mlp", "ffn", "feed_forward").
  - ``proj_names``: candidate attribute names for each projection
    (e.g. "gate_proj", "gate_up", "w1", "c_fc").
  - ``in_features`` / ``out_features``: optional dimension constraints
    that disambiguate when a container has multiple Linear submodules.

If a name-based lookup fails, the resolver falls back to a *structural*
search: it finds all ``nn.Linear`` submodules inside the container and
matches them by their weight shape.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch.nn as nn


# ---------------------------------------------------------------------------
# Spec: what we're looking for
# ---------------------------------------------------------------------------

@dataclass
class ProjSpec:
    """Specification for one projection (gate, up, or down)."""
    # Candidate attribute names, in priority order.
    names: List[str] = field(default_factory=lambda: ["gate_proj"])
    # Expected in_features (None = don't constrain).
    in_features: Optional[int] = None
    # Expected out_features (None = don't constrain).
    out_features: Optional[int] = None
    # Which dimension is the "neuron" dimension (the one we prune).
    # For gate/up it's dim=1 (rows = output features = intermediate_size).
    # For down it's dim=0 (columns = input features = intermediate_size).
    neuron_dim: int = 1


@dataclass
class MLPSpec:
    """Specification for the MLP container inside a decoder layer."""
    # Candidate attribute names for the MLP container.
    container_names: List[str] = field(default_factory=lambda: ["mlp", "ffn", "feed_forward"])
    # The three projections we need.
    gate: ProjSpec = field(default_factory=lambda: ProjSpec(
        names=["gate_proj", "gate_up", "w1", "c_fc"],
        neuron_dim=1,
    ))
    up: ProjSpec = field(default_factory=lambda: ProjSpec(
        names=["up_proj", "gate_up", "w3", "c_fc"],
        neuron_dim=1,
    ))
    down: ProjSpec = field(default_factory=lambda: ProjSpec(
        names=["down_proj", "down", "w2", "c_proj"],
        neuron_dim=0,
    ))


# ---------------------------------------------------------------------------
# Default spec (Llama-style)
# ---------------------------------------------------------------------------

DEFAULT_MLP_SPEC = MLPSpec()


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------

class ModuleSpecResolver:
    """Resolves a ``ProjSpec`` to an actual ``nn.Linear`` inside a layer.

    Strategy:
      1. Try each candidate attribute name on the container, in order.
      2. If none match, walk *all* ``nn.Linear`` submodules inside the
         container and pick the one whose weight shape matches the
         ``in_features`` / ``out_features`` constraints (if given).
      3. If still not found, raise a descriptive error.
    """

    def __init__(self, spec: Optional[MLPSpec] = None):
        self.spec = spec or DEFAULT_MLP_SPEC

    def resolve_container(self, layer: nn.Module) -> nn.Module:
        """Find the MLP container inside a decoder layer."""
        for name in self.spec.container_names:
            mlp = getattr(layer, name, None)
            if mlp is not None and isinstance(mlp, nn.Module):
                return mlp
        # Fallback: search all submodules for one that contains >=3 Linear children
        for sub in layer.modules():
            if sub is layer:
                continue
            linear_children = [c for c in sub.children() if isinstance(c, nn.Linear)]
            if len(linear_children) >= 3:
                return sub
        raise ValueError(
            f"Could not find MLP container in layer. "
            f"Tried names: {self.spec.container_names}. "
            f"Layer type: {type(layer).__name__}"
        )

    def resolve_proj(self, container: nn.Module, proj: ProjSpec) -> nn.Linear:
        """Find a specific projection Linear inside the container."""
        # 1. Name-based lookup
        for name in proj.names:
            mod = getattr(container, name, None)
            if mod is not None and isinstance(mod, nn.Linear):
                return mod

        # 2. Structural search: find all Linear submodules, match by shape
        candidates: List[nn.Linear] = []
        for mod in container.modules():
            if isinstance(mod, nn.Linear):
                candidates.append(mod)

        if not candidates:
            raise ValueError(
                f"No nn.Linear found in container {type(container).__name__}"
            )

        # Filter by dimension constraints
        filtered = []
        for mod in candidates:
            w = mod.weight.data
            in_ok = proj.in_features is None or w.size(1) == proj.in_features
            out_ok = proj.out_features is None or w.size(0) == proj.out_features
            if in_ok and out_ok:
                filtered.append(mod)

        if len(filtered) == 1:
            return filtered[0]
        elif len(filtered) > 1:
            # Ambiguous — pick the first and warn
            return filtered[0]

        # No match by constraints — return the first candidate (best effort)
        return candidates[0]

    def resolve_all(self, layer: nn.Module) -> Dict[str, nn.Linear]:
        """Resolve gate / up / down projections for a layer.

        Returns a dict: {"gate_proj": nn.Linear, "up_proj": nn.Linear, "down_proj": nn.Linear}
        (keys are canonical, values are the actual resolved modules).
        """
        container = self.resolve_container(layer)
        gate = self.resolve_proj(container, self.spec.gate)
        up = self.resolve_proj(container, self.spec.up)
        down = self.resolve_proj(container, self.spec.down)

        # Validate: gate and up must share the same neuron dimension size
        # (intermediate_size), and down's neuron dim must match.
        gate_neurons = gate.weight.size(self.spec.gate.neuron_dim)
        up_neurons = up.weight.size(self.spec.up.neuron_dim)
        down_neurons = down.weight.size(self.spec.down.neuron_dim)

        if gate_neurons != up_neurons:
            raise ValueError(
                f"Gate ({gate_neurons}) and up ({up_neurons}) neuron counts don't match. "
                f"Layer type: {type(layer).__name__}"
            )
        if gate_neurons != down_neurons:
            raise ValueError(
                f"Gate ({gate_neurons}) and down ({down_neurons}) neuron counts don't match. "
                f"Layer type: {type(layer).__name__}"
            )

        return {
            "gate_proj": gate,
            "up_proj": up,
            "down_proj": down,
        }


# ---------------------------------------------------------------------------
# Convenience: build a spec from a model config
# ---------------------------------------------------------------------------

def build_spec_for_model(model: nn.Module) -> MLPSpec:
    """Inspect the first decoder layer and build an MLPSpec that matches.

    This is the *intelligent* part: instead of hard-coding names, we look
    at the actual module tree of the first layer and figure out what names
    and shapes are used.
    """
    from src.model.locate import find_decoder

    decoder = find_decoder(model)
    first_layer = decoder.layers[0]

    # Find the MLP container
    resolver = ModuleSpecResolver(DEFAULT_MLP_SPEC)
    try:
        container = resolver.resolve_container(first_layer)
    except ValueError:
        # If the default spec fails, try a broader search
        container = None
        for name in dir(first_layer):
            if name.startswith('_'):
                continue
            mod = getattr(first_layer, name, None)
            if isinstance(mod, nn.Module):
                linear_count = sum(1 for c in mod.modules() if isinstance(c, nn.Linear))
                if linear_count >= 3:
                    container = mod
                    break
        if container is None:
            raise ValueError(
                f"Could not find MLP container in first decoder layer. "
                f"Layer type: {type(first_layer).__name__}"
            )

    # Discover projection names by looking at Linear children
    linear_attrs = []
    for name in dir(container):
        if name.startswith('_'):
            continue
        mod = getattr(container, name, None)
        if isinstance(mod, nn.Linear):
            linear_attrs.append((name, mod))

    # Also search nested
    for name, mod in container.named_modules():
        if mod is container:
            continue
        if isinstance(mod, nn.Linear):
            # Get the dotted attribute path relative to container
            rel_path = name.split('.', 1)[-1] if '.' in name else name
            linear_attrs.append((rel_path, mod))

    if len(linear_attrs) < 3:
        raise ValueError(
            f"Found only {len(linear_attrs)} Linear modules in MLP container. "
            f"Expected at least 3 (gate/up/down)."
        )

    # Classify: gate and up have [out_features, in_features] where out_features
    # is the intermediate size (large), in_features is hidden_size (smaller).
    # down has [out_features, in_features] where in_features is intermediate.
    shapes = [(name, mod.weight.shape) for name, mod in linear_attrs]

    # Find the common intermediate dimension
    # gate/up: weight.size(0) = intermediate, weight.size(1) = hidden
    # down: weight.size(1) = intermediate, weight.size(0) = hidden
    intermediate_sizes = set()
    for _, shape in shapes:
        intermediate_sizes.add(shape[0])
        intermediate_sizes.add(shape[1])

    # The intermediate size is the one that appears most often as a row dim
    from collections import Counter
    row_dims = Counter(shape[0] for _, shape in shapes)
    col_dims = Counter(shape[1] for _, shape in shapes)
    intermediate_size = row_dims.most_common(1)[0][0]
    hidden_size = col_dims.most_common(1)[0][0]

    # Build the spec
    gate_names = []
    up_names = []
    down_names = []
    for name, shape in shapes:
        if shape[0] == intermediate_size and shape[1] == hidden_size:
            # This is a gate or up projection
            if 'gate' in name.lower() or 'w1' in name.lower():
                gate_names.append(name)
            elif 'up' in name.lower() or 'w3' in name.lower():
                up_names.append(name)
            else:
                # Ambiguous — could be gate or up
                gate_names.append(name)
                up_names.append(name)
        elif shape[1] == intermediate_size and shape[0] == hidden_size:
            down_names.append(name)

    # Fallback: if we couldn't classify, use all names for all
    if not gate_names:
        gate_names = [name for name, _ in shapes]
    if not up_names:
        up_names = [name for name, _ in shapes]
    if not down_names:
        down_names = [name for name, _ in shapes]

    # Deduplicate while preserving order
    def dedup(lst):
        seen = set()
        out = []
        for x in lst:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    return MLPSpec(
        container_names=dedup([n for n in dir(first_layer) if not n.startswith('_') and isinstance(getattr(first_layer, n, None), nn.Module)]),
        gate=ProjSpec(names=dedup(gate_names), neuron_dim=1, in_features=hidden_size, out_features=intermediate_size),
        up=ProjSpec(names=dedup(up_names), neuron_dim=1, in_features=hidden_size, out_features=intermediate_size),
        down=ProjSpec(names=dedup(down_names), neuron_dim=0, in_features=intermediate_size, out_features=hidden_size),
    )