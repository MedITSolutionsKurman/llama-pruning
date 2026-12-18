from src.func.energy.calculate import calculate_weight_energy
from torch import nn
from typing import Dict, Optional
import torch

from src.model.module_spec import ModuleSpecResolver


def analyze_layer_energy(
    mlp: nn.Module,
    method: str = 'frobenius',
    resolver: Optional[ModuleSpecResolver] = None,
) -> Dict[str, torch.Tensor]:
    """Calculate energy metrics for MLP layer.

    Uses ModuleSpecResolver to find gate/up/down projections structurally
    instead of hard-coding ``mlp.gate_proj``.
    """
    if isinstance(mlp, dict):
        gate_proj = mlp["gate_proj"]
        up_proj = mlp["up_proj"]
        down_proj = mlp["down_proj"]
    elif hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj"):
        gate_proj = mlp.gate_proj
        up_proj = mlp.up_proj
        down_proj = mlp.down_proj
    else:
        r = resolver or ModuleSpecResolver()
        projs = r.resolve_all(mlp)
        gate_proj = projs["gate_proj"]
        up_proj = projs["up_proj"]
        down_proj = projs["down_proj"]

    with torch.no_grad():
        energies = {
            "gate": calculate_weight_energy(gate_proj.weight, method=method),
            "up": calculate_weight_energy(up_proj.weight, method=method),
            "down": calculate_weight_energy(down_proj.weight, method=method),
        }
    return energies