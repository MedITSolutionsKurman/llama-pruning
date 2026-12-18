from typing import Dict, Optional, Union

import torch
from torch import nn

from src.func.energy.calculate import calculate_weight_energy
from src.model.module_spec import ModuleSpecResolver, ResolvedMLP


def analyze_layer_energy(
    mlp: Union[ResolvedMLP, nn.Module, dict],
    method: str = "frobenius",
    resolver: Optional[ModuleSpecResolver] = None,
) -> Dict[str, torch.Tensor]:
    """Calculate energy metrics for any resolved or raw MLP layer."""
    if isinstance(mlp, ResolvedMLP):
        gate_w = mlp.get_gate_weight()
        up_w = mlp.get_up_weight()
        down_w = mlp.get_down_weight()
    elif isinstance(mlp, dict):
        gate_w = mlp["gate_proj"].weight if "gate_proj" in mlp else None
        up_w = mlp["up_proj"].weight
        down_w = mlp["down_proj"].weight
    else:
        r = resolver or ModuleSpecResolver()
        resolved = r.resolve_mlp(mlp)
        gate_w = resolved.get_gate_weight()
        up_w = resolved.get_up_weight()
        down_w = resolved.get_down_weight()

    with torch.no_grad():
        energies: Dict[str, torch.Tensor] = {}
        if gate_w is not None:
            energies["gate"] = calculate_weight_energy(gate_w, method=method)
        energies["up"] = calculate_weight_energy(up_w, method=method)
        energies["down"] = calculate_weight_energy(down_w, method=method)
    return energies
