from typing import List, Optional

import torch

from src.model.module_spec import MLPArchitecture, ModuleSpecResolver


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
        """Register forward/backward hooks for each MLP projection using ResolvedMLP."""
        from src.model.locate import find_decoder

        decoder = find_decoder(model)
        if decoder.mlp_spec:
            self.resolver = ModuleSpecResolver(decoder.mlp_spec)
        for i, layer in enumerate(decoder.layers):
            name = f"layer_{i}"
            resolved = self.resolver.resolve_mlp(layer)
            if resolved.architecture != MLPArchitecture.GATED_SEPARATE:
                raise ValueError(
                    "Legacy mka2g ActivationGradientHooks only supports separate gate/up/down MLPs. "
                    "Use data-aware scorers (wanda / taylor / obs) for fused or 2-layer MLPs."
                )
            for proj_key, proj in resolved.linear_modules():
                self.handles.append(proj.register_forward_hook(self.hook_fn(name + "." + proj_key)))
                self.handles.append(
                    proj.register_full_backward_hook(self.backward_hook_fn(name + "." + proj_key))
                )

    def get_layer_statistics(
        self, layer_name: str
    ) -> tuple[List[torch.Tensor], List[torch.Tensor]]:
        return (
            [self.activations.get(layer_name + "." + k, torch.zeros(1)) for k in _PROJ_KEYS],
            [self.gradients.get(layer_name + "." + k, torch.zeros(1)) for k in _PROJ_KEYS],
        )

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.activations.clear()
        self.gradients.clear()
