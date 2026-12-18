"""Generic MLP architecture discovery and projection resolution.

Supports three structured MLP topologies without hard-coding Llama names:
  * ``GATED_SEPARATE``: gate_proj / up_proj / down_proj (Llama, Mistral, Qwen, Gemma, SmolLM)
  * ``GATED_FUSED``:    gate_up_proj + down_proj (Phi-3, BrainCell)
  * ``STANDARD_2LAYER``: fc1/c_fc + fc2/c_proj (GPT-2, OPT, Falcon)
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class MLPArchitecture(str, Enum):
    GATED_SEPARATE = "gated_separate"
    GATED_FUSED = "gated_fused"
    STANDARD_2LAYER = "standard_2layer"


@dataclass
class ProjSpec:
    """Specification for one projection inside an MLP container."""

    names: List[str] = field(default_factory=lambda: ["gate_proj"])
    in_features: Optional[int] = None
    out_features: Optional[int] = None
    # PyTorch nn.Linear.weight has shape (out_features, in_features).
    # For gate / up / gate_up, intermediate neurons are dim=0 (rows).
    # For down, intermediate neurons are dim=1 (columns).
    neuron_dim: int = 0


@dataclass
class MLPSpec:
    """Specification for locating the MLP container and projections in a layer."""

    container_names: List[str] = field(
        default_factory=lambda: ["mlp", "ffn", "feed_forward", "feedforward"]
    )
    architecture: Optional[MLPArchitecture] = None
    gate: ProjSpec = field(
        default_factory=lambda: ProjSpec(
            names=["gate_proj", "w1", "gate"],
            neuron_dim=0,
        )
    )
    up: ProjSpec = field(
        default_factory=lambda: ProjSpec(
            names=["up_proj", "w3", "up", "fc1", "c_fc", "dense_h_to_4h", "wi"],
            neuron_dim=0,
        )
    )
    gate_up: ProjSpec = field(
        default_factory=lambda: ProjSpec(
            names=["gate_up_proj", "gate_up", "w13"],
            neuron_dim=0,
        )
    )
    down: ProjSpec = field(
        default_factory=lambda: ProjSpec(
            names=["down_proj", "w2", "down", "fc2", "c_proj", "dense_4h_to_h", "wo"],
            neuron_dim=1,
        )
    )


DEFAULT_MLP_SPEC = MLPSpec()


def _get_submodule_by_path(root: nn.Module, path: str) -> Optional[nn.Module]:
    """Traverse a dotted attribute path on ``root``, returning None if missing."""
    cur: nn.Module = root
    for part in path.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur


def _set_submodule_by_path(root: nn.Module, path: str, value: nn.Module) -> None:
    """Replace a submodule at a dotted path on ``root``."""
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], value)


@dataclass
class ResolvedMLP:
    """Unified handle for reading, hooking, scoring, and replacing an MLP."""

    container: nn.Module
    container_attr: Optional[str]
    architecture: MLPArchitecture
    intermediate_size: int
    hidden_size: int
    down_proj: nn.Linear
    down_attr: str
    gate_proj: Optional[nn.Linear] = None
    gate_attr: Optional[str] = None
    up_proj: Optional[nn.Linear] = None
    up_attr: Optional[str] = None
    gate_up_proj: Optional[nn.Linear] = None
    gate_up_attr: Optional[str] = None

    def get_gate_weight(self) -> Optional[torch.Tensor]:
        if self.architecture == MLPArchitecture.GATED_SEPARATE and self.gate_proj is not None:
            return self.gate_proj.weight.data
        if self.architecture == MLPArchitecture.GATED_FUSED and self.gate_up_proj is not None:
            return self.gate_up_proj.weight.data[: self.intermediate_size]
        return None

    def get_up_weight(self) -> torch.Tensor:
        if self.architecture == MLPArchitecture.GATED_FUSED and self.gate_up_proj is not None:
            return self.gate_up_proj.weight.data[self.intermediate_size :]
        assert self.up_proj is not None
        return self.up_proj.weight.data

    def get_down_weight(self) -> torch.Tensor:
        return self.down_proj.weight.data

    def get_gate_bias(self) -> Optional[torch.Tensor]:
        if self.architecture == MLPArchitecture.GATED_SEPARATE and self.gate_proj is not None:
            return self.gate_proj.bias.data if self.gate_proj.bias is not None else None
        if self.architecture == MLPArchitecture.GATED_FUSED and self.gate_up_proj is not None:
            if self.gate_up_proj.bias is None:
                return None
            return self.gate_up_proj.bias.data[: self.intermediate_size]
        return None

    def get_up_bias(self) -> Optional[torch.Tensor]:
        if self.architecture == MLPArchitecture.GATED_FUSED and self.gate_up_proj is not None:
            if self.gate_up_proj.bias is None:
                return None
            return self.gate_up_proj.bias.data[self.intermediate_size :]
        if self.up_proj is not None and self.up_proj.bias is not None:
            return self.up_proj.bias.data
        return None

    def get_down_bias(self) -> Optional[torch.Tensor]:
        return self.down_proj.bias.data if self.down_proj.bias is not None else None

    def linear_modules(self) -> List[Tuple[str, nn.Linear]]:
        """All actual nn.Linear modules owned by this MLP, keyed canonically."""
        if self.architecture == MLPArchitecture.GATED_SEPARATE:
            assert self.gate_proj is not None and self.up_proj is not None
            return [
                ("gate_proj", self.gate_proj),
                ("up_proj", self.up_proj),
                ("down_proj", self.down_proj),
            ]
        if self.architecture == MLPArchitecture.GATED_FUSED:
            assert self.gate_up_proj is not None
            return [
                ("gate_up_proj", self.gate_up_proj),
                ("down_proj", self.down_proj),
            ]
        assert self.up_proj is not None
        return [
            ("up_proj", self.up_proj),
            ("down_proj", self.down_proj),
        ]

    def replace_projections(
        self,
        new_down: nn.Linear,
        new_gate: Optional[nn.Linear] = None,
        new_up: Optional[nn.Linear] = None,
        new_gate_up: Optional[nn.Linear] = None,
    ) -> None:
        """Replace MLP projections on the underlying container regardless of naming."""
        if self.architecture == MLPArchitecture.GATED_SEPARATE:
            assert self.gate_attr and self.up_attr and new_gate is not None and new_up is not None
            if self.gate_proj is not None:
                self.gate_proj.weight.data = self.gate_proj.weight.data.cpu()
            if self.up_proj is not None:
                self.up_proj.weight.data = self.up_proj.weight.data.cpu()
            self.down_proj.weight.data = self.down_proj.weight.data.cpu()

            _set_submodule_by_path(self.container, self.gate_attr, new_gate)
            _set_submodule_by_path(self.container, self.up_attr, new_up)
            _set_submodule_by_path(self.container, self.down_attr, new_down)
            self.gate_proj = new_gate
            self.up_proj = new_up
            self.down_proj = new_down
        elif self.architecture == MLPArchitecture.GATED_FUSED:
            assert self.gate_up_attr and new_gate_up is not None
            if self.gate_up_proj is not None:
                self.gate_up_proj.weight.data = self.gate_up_proj.weight.data.cpu()
            self.down_proj.weight.data = self.down_proj.weight.data.cpu()

            _set_submodule_by_path(self.container, self.gate_up_attr, new_gate_up)
            _set_submodule_by_path(self.container, self.down_attr, new_down)
            self.gate_up_proj = new_gate_up
            self.down_proj = new_down
        else:
            assert self.up_attr and new_up is not None
            if self.up_proj is not None:
                self.up_proj.weight.data = self.up_proj.weight.data.cpu()
            self.down_proj.weight.data = self.down_proj.weight.data.cpu()

            _set_submodule_by_path(self.container, self.up_attr, new_up)
            _set_submodule_by_path(self.container, self.down_attr, new_down)
            self.up_proj = new_up
            self.down_proj = new_down

        self.intermediate_size = new_down.in_features


def _collect_linears(container: nn.Module) -> List[Tuple[str, nn.Linear]]:
    """Collect unique (relative_path, nn.Linear) pairs inside a container."""
    out: List[Tuple[str, nn.Linear]] = []
    seen_ids = set()
    for name, mod in container.named_modules():
        if mod is container or not name:
            continue
        if isinstance(mod, nn.Linear) and id(mod) not in seen_ids:
            seen_ids.add(id(mod))
            out.append((name, mod))
    return out


def _classify_mlp_linears(
    linears: List[Tuple[str, nn.Linear]],
    spec: MLPSpec,
) -> Optional[Tuple[MLPArchitecture, int, int, Dict[str, Tuple[str, nn.Linear]]]]:
    """Identify MLP architecture and map canonical roles -> (attr_path, module).

    Rejects attention blocks cleanly because attention projections do not form
    an expanding/contracting (I, H) + (H, I) or (2I, H) + (H, I) MLP topology.
    """
    if len(linears) < 2:
        return None

    by_name = {name: mod for name, mod in linears}

    def pick_by_names(names: List[str], exclude: set) -> Optional[Tuple[str, nn.Linear]]:
        for n in names:
            if n in by_name and n not in exclude:
                return n, by_name[n]
            leaf_matches = [
                (path, mod)
                for path, mod in linears
                if path not in exclude and path.split(".")[-1] == n
            ]
            if len(leaf_matches) == 1:
                return leaf_matches[0]
        return None

    # 1. Try explicit name-based resolution with strict shape validation.
    down_hit = pick_by_names(spec.down.names, set())
    if down_hit is not None:
        down_name, down_mod = down_hit
        hidden_size, inter_size = down_mod.out_features, down_mod.in_features
        used = {down_name}

        gate_hit = pick_by_names(spec.gate.names, used)
        if gate_hit is not None:
            used_with_gate = used | {gate_hit[0]}
            up_hit = pick_by_names(spec.up.names, used_with_gate)
            if (
                up_hit is not None
                and gate_hit[1].out_features == inter_size
                and gate_hit[1].in_features == hidden_size
                and up_hit[1].out_features == inter_size
                and up_hit[1].in_features == hidden_size
            ):
                return (
                    MLPArchitecture.GATED_SEPARATE,
                    inter_size,
                    hidden_size,
                    {"gate": gate_hit, "up": up_hit, "down": down_hit},
                )

        fused_hit = pick_by_names(spec.gate_up.names, used)
        if (
            fused_hit is not None
            and fused_hit[1].out_features == 2 * inter_size
            and fused_hit[1].in_features == hidden_size
        ):
            return (
                MLPArchitecture.GATED_FUSED,
                inter_size,
                hidden_size,
                {"gate_up": fused_hit, "down": down_hit},
            )

        up_hit = pick_by_names(spec.up.names, used)
        if (
            up_hit is not None
            and up_hit[1].out_features == inter_size
            and up_hit[1].in_features == hidden_size
            and len(linears) == 2
        ):
            return (
                MLPArchitecture.STANDARD_2LAYER,
                inter_size,
                hidden_size,
                {"up": up_hit, "down": down_hit},
            )

    # 2. Structural shape-based classification (works for arbitrary attribute names).
    # Require expanding intermediate_size > hidden_size when guessing purely by shape
    # so square/shrinking attention blocks (q/k/v/o) are never misclassified.
    for down_name, down_mod in linears:
        hidden_size, inter_size = down_mod.out_features, down_mod.in_features
        if inter_size <= hidden_size:
            continue

        # Check GATED_SEPARATE: two (inter_size, hidden_size) projections.
        expanding = [
            (n, m)
            for n, m in linears
            if n != down_name and m.out_features == inter_size and m.in_features == hidden_size
        ]
        if len(expanding) == 2:
            # Prefer gate-like name first if identifiable.
            e0, e1 = expanding[0], expanding[1]
            if ("up" in e0[0].lower() or "w3" in e0[0].lower()) and not (
                "up" in e1[0].lower() or "w3" in e1[0].lower()
            ):
                e0, e1 = e1, e0
            elif ("gate" in e1[0].lower() or "w1" in e1[0].lower()) and not (
                "gate" in e0[0].lower() or "w1" in e0[0].lower()
            ):
                e0, e1 = e1, e0
            return (
                MLPArchitecture.GATED_SEPARATE,
                inter_size,
                hidden_size,
                {"gate": e0, "up": e1, "down": (down_name, down_mod)},
            )

        # Check GATED_FUSED: one (2 * inter_size, hidden_size) projection.
        fused = [
            (n, m)
            for n, m in linears
            if n != down_name
            and m.out_features == 2 * inter_size
            and m.in_features == hidden_size
        ]
        if len(fused) == 1:
            return (
                MLPArchitecture.GATED_FUSED,
                inter_size,
                hidden_size,
                {"gate_up": fused[0], "down": (down_name, down_mod)},
            )

        # Check STANDARD_2LAYER: one (inter_size, hidden_size) projection.
        if len(expanding) == 1 and len(linears) == 2:
            return (
                MLPArchitecture.STANDARD_2LAYER,
                inter_size,
                hidden_size,
                {"up": expanding[0], "down": (down_name, down_mod)},
            )

    return None


class ModuleSpecResolver:
    """Resolves a decoder layer or MLP container to a ``ResolvedMLP``."""

    def __init__(self, spec: Optional[MLPSpec] = None):
        self.spec = spec or DEFAULT_MLP_SPEC

    def resolve_container(self, layer: nn.Module) -> nn.Module:
        resolved = self.resolve_mlp(layer)
        return resolved.container

    def resolve_mlp(self, layer_or_container: nn.Module) -> ResolvedMLP:
        """Resolve an MLP from either a decoder layer or an MLP container itself."""
        # First check if `layer_or_container` is a decoder layer containing a named MLP.
        for name in self.spec.container_names:
            sub = _get_submodule_by_path(layer_or_container, name)
            if sub is not None and isinstance(sub, nn.Module):
                classified = _classify_mlp_linears(_collect_linears(sub), self.spec)
                if classified is not None:
                    return self._build_resolved(sub, name, classified)

        # Next check direct child modules (skipping obvious attention/norm blocks first).
        children = list(layer_or_container.named_children())
        ordered_children = sorted(
            children,
            key=lambda kv: (
                any(tok in kv[0].lower() for tok in ("attn", "attention", "norm")),
                kv[0],
            ),
        )
        for name, sub in ordered_children:
            classified = _classify_mlp_linears(_collect_linears(sub), self.spec)
            if classified is not None:
                return self._build_resolved(sub, name, classified)

        # Finally check if `layer_or_container` itself IS the MLP container.
        direct = _classify_mlp_linears(_collect_linears(layer_or_container), self.spec)
        if direct is not None:
            return self._build_resolved(layer_or_container, None, direct)

        raise ValueError(
            f"Could not resolve MLP in {type(layer_or_container).__name__}. "
            f"Tried container names: {self.spec.container_names}."
        )

    def resolve_all(self, layer: nn.Module) -> Dict[str, nn.Linear]:
        """Backward-compatible projection dict for callers expecting linear maps."""
        mlp = self.resolve_mlp(layer)
        return dict(mlp.linear_modules())

    @staticmethod
    def _build_resolved(
        container: nn.Module,
        container_attr: Optional[str],
        classified: Tuple[MLPArchitecture, int, int, Dict[str, Tuple[str, nn.Linear]]],
    ) -> ResolvedMLP:
        arch, inter_size, hidden_size, roles = classified
        down_attr, down_mod = roles["down"]
        gate_attr, gate_mod = roles.get("gate", (None, None))
        up_attr, up_mod = roles.get("up", (None, None))
        gate_up_attr, gate_up_mod = roles.get("gate_up", (None, None))
        return ResolvedMLP(
            container=container,
            container_attr=container_attr,
            architecture=arch,
            intermediate_size=inter_size,
            hidden_size=hidden_size,
            gate_proj=gate_mod,
            gate_attr=gate_attr,
            up_proj=up_mod,
            up_attr=up_attr,
            gate_up_proj=gate_up_mod,
            gate_up_attr=gate_up_attr,
            down_proj=down_mod,
            down_attr=down_attr,
        )


def build_spec_from_layer(first_layer: nn.Module) -> MLPSpec:
    """Inspect a single decoder layer and synthesize an exact MLPSpec.

    Does NOT call ``find_decoder``, avoiding recursion when invoked by
    ``find_decoder``.
    """
    resolved = ModuleSpecResolver(DEFAULT_MLP_SPEC).resolve_mlp(first_layer)
    container_names = (
        [resolved.container_attr]
        if resolved.container_attr is not None
        else list(DEFAULT_MLP_SPEC.container_names)
    )
    return MLPSpec(
        container_names=container_names,
        architecture=resolved.architecture,
        gate=ProjSpec(
            names=[resolved.gate_attr] if resolved.gate_attr else list(DEFAULT_MLP_SPEC.gate.names),
            in_features=resolved.hidden_size,
            out_features=resolved.intermediate_size,
            neuron_dim=0,
        ),
        up=ProjSpec(
            names=[resolved.up_attr] if resolved.up_attr else list(DEFAULT_MLP_SPEC.up.names),
            in_features=resolved.hidden_size,
            out_features=resolved.intermediate_size,
            neuron_dim=0,
        ),
        gate_up=ProjSpec(
            names=(
                [resolved.gate_up_attr]
                if resolved.gate_up_attr
                else list(DEFAULT_MLP_SPEC.gate_up.names)
            ),
            in_features=resolved.hidden_size,
            out_features=2 * resolved.intermediate_size,
            neuron_dim=0,
        ),
        down=ProjSpec(
            names=[resolved.down_attr],
            in_features=resolved.intermediate_size,
            out_features=resolved.hidden_size,
            neuron_dim=1,
        ),
    )


def build_spec_for_model(model: nn.Module) -> MLPSpec:
    """Convenience wrapper that locates the decoder and returns its MLPSpec."""
    from src.model.locate import find_decoder

    decoder = find_decoder(model)
    return decoder.mlp_spec or build_spec_from_layer(decoder.layers[0])
