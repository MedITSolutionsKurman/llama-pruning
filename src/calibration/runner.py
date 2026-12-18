from logging import getLogger
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.calibration.hooks import CalibrationHooks, StopAfterLayerException
from src.calibration.stats import CalibrationStats
from src.model.locate import find_decoder
from src.model.module_spec import ModuleSpecResolver

logger = getLogger()


def run_calibration(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
    collect_grads: bool = False,
    collect_gram: bool = False,
    collect_act_grads: bool = False,
    collect_block_influence: bool = False,
    layer_indices: Optional[Sequence[int]] = None,
    stop_after_layer: Optional[int] = None,
    autocast_dtype: Optional[torch.dtype] = None,
    show_progress: bool = True,
) -> CalibrationStats:
    """Runs a forward (and optionally backward) calibration pass over ``dataloader``.

    Supports:
      * Standard parallel pass over all layers (``layer_indices=None``)
      * Single-layer sequential pass with early exit (``layer_indices=[idx]``,
        ``stop_after_layer=idx`` when forward-only) so only one Gram matrix is
        ever allocated and each layer calibrates on pruned upstream outputs.
    """
    needs_backward = collect_grads or collect_act_grads
    # Cannot abort forward pass early if we need loss.backward().
    effective_stop = None if needs_backward else stop_after_layer

    hooks = CalibrationHooks(
        collect_grads=collect_grads,
        collect_gram=collect_gram,
        collect_act_grads=collect_act_grads,
        collect_block_influence=collect_block_influence,
        layer_indices=layer_indices,
        stop_after_layer=effective_stop,
    )
    hooks.register(model)

    was_training = model.training
    model.train(False)

    saved_requires_grad: Dict[int, bool] = {}
    if needs_backward:
        for p in model.parameters():
            saved_requires_grad[id(p)] = p.requires_grad
            p.requires_grad_(False)
        decoder = find_decoder(model)
        resolver = (
            ModuleSpecResolver(decoder.mlp_spec)
            if decoder.mlp_spec
            else ModuleSpecResolver()
        )
        target_set = set(layer_indices) if layer_indices is not None else None
        for idx, layer in enumerate(decoder.layers):
            if target_set is not None and idx not in target_set:
                continue
            resolved = resolver.resolve_mlp(layer)
            for _, proj in resolved.linear_modules():
                proj.weight.requires_grad_(True)

    if show_progress:
        logger.info(
            f"Running calibration pass (grads={collect_grads}, act_grads={collect_act_grads}, "
            f"gram={collect_gram}, layers={layer_indices or 'all'}) over "
            f"{len(dataloader)} batches..."
        )

    iterator = tqdm(dataloader, desc="Calibration") if show_progress else dataloader

    try:
        for batch in iterator:
            input_ids = batch["input_ids"]
            if input_ids.dim() == 3:
                input_ids = input_ids.squeeze(1)
            input_ids = input_ids.to(device)

            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                if attention_mask.dim() == 3:
                    attention_mask = attention_mask.squeeze(1)
                attention_mask = attention_mask.to(device)

            hooks.set_attention_mask(attention_mask)

            forward_kwargs = dict(attention_mask=attention_mask, return_dict=True)
            if needs_backward:
                if "labels" in batch and batch["labels"] is not None:
                    labels = batch["labels"]
                    if labels.dim() == 3:
                        labels = labels.squeeze(1)
                    labels = labels.to(device)
                else:
                    labels = input_ids.clone()
                if attention_mask is not None:
                    labels = labels.masked_fill(attention_mask == 0, -100)
                forward_kwargs["labels"] = labels

            if device == "cuda" and autocast_dtype is not None:
                ctx = torch.amp.autocast(device_type="cuda", dtype=autocast_dtype)
            else:
                ctx = _NullCtx()

            if needs_backward:
                with ctx:
                    outputs = model(input_ids, **forward_kwargs)
                    outputs.loss.backward()
                if collect_grads:
                    hooks.accumulate_grads(model)
                model.zero_grad(set_to_none=True)
            else:
                with torch.no_grad(), ctx:
                    try:
                        model(input_ids, **forward_kwargs)
                    except StopAfterLayerException:
                        pass

            if device == "cuda":
                torch.cuda.empty_cache()
    finally:
        hooks.remove()
        if saved_requires_grad:
            for p in model.parameters():
                if id(p) in saved_requires_grad:
                    p.requires_grad_(saved_requires_grad[id(p)])
        if was_training:
            model.train(True)

    return hooks.stats


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False
