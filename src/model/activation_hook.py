from typing import Dict, List, Optional

import torch.nn as nn
import torch

from src.model.module_spec import ModuleSpecResolver


# Canonical projection keys.
_PROJ_KEYS = ("gate_proj", "up_proj", "down_proj")


class ActivationGradientHooks:
    def __init__(self, max_stored: int = 1000, resolver: Optional[ModuleSpecResolver] = None):
        self.activations = {}
        self.gradients = {}
        self.handles = []
        self.max_stored = max_stored
        self.resolver = resolver or ModuleSpecResolver()

    def hook_fn(self, name):
        def hook(module, input, output):
            if isinstance(output, tuple):
                output = output[0]
            if name not in self.activations:
                self.activations[name] = torch.zeros(output.shape[1:]).detach().cpu().float().numpy()
            self.activations[name] += output.detach().mean(dim=0).cpu().float().numpy()
        return hook

    def backward_hook_fn(self, name):
        def hook(module, grad_input, grad_output):
            grad = grad_output[0] if isinstance(grad_output, tuple) else grad_output
            if name not in self.gradients:
                self.gradients[name] = torch.zeros(grad.shape[1:]).detach().cpu().float().numpy()
            self.gradients[name] += grad.detach().mean(dim=0).cpu().float().numpy()
        return hook

    def register_hooks(self, model):
        """Register hooks for each MLP layer in the model.

        Uses ModuleSpecResolver to find gate/up/down projections structurally
        instead of hard-coding ``layer.mlp.gate_proj``.
        """
        from src.model.locate import find_decoder
        decoder = find_decoder(model)
        if decoder.mlp_spec:
            self.resolver = ModuleSpecResolver(decoder.mlp_spec)
        for i, layer in enumerate(decoder.layers):
            name = f"layer_{i}"
            projs = self.resolver.resolve_all(layer)
            for proj_key in _PROJ_KEYS:
                proj = projs[proj_key]
                handle_forward = proj.register_forward_hook(
                    self.hook_fn(name + '.' + proj_key)
                )
                handle_backward = proj.register_full_backward_hook(
                    self.backward_hook_fn(name + '.' + proj_key)
                )
                self.handles.append(handle_forward)
                self.handles.append(handle_backward)

    def get_layer_statistics(
        self, layer_name: str
    ) -> tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Get activation and gradient statistics for a specific layer."""
        return (
            [self.activations.get(layer_name + '.' + k, torch.zeros(1)) for k in _PROJ_KEYS],
            [self.gradients.get(layer_name + '.' + k, torch.zeros(1)) for k in _PROJ_KEYS],
        )

    def remove_hooks(self):
        """Remove all hooks and clear stored activations/gradients."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.activations.clear()
        self.gradients.clear()