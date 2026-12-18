from logging import getLogger
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.calibration.hooks import CalibrationHooks
from src.calibration.stats import CalibrationStats
from src.model.locate import find_decoder
from src.model.module_spec import ModuleSpecResolver

logger = getLogger()


def run_calibration(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
    collect_grads: bool = False,
    autocast_dtype: Optional[torch.dtype] = None,
) -> CalibrationStats:
    """Runs a forward (and optionally backward) pass over a calibration dataloader."""
    hooks = CalibrationHooks(collect_grads=collect_grads)
    hooks.register(model)

    was_training = model.training
    model.train(False)

    saved_requires_grad: Dict[int, bool] = {}
    if collect_grads:
        for p in model.parameters():
            saved_requires_grad[id(p)] = p.requires_grad
            p.requires_grad_(False)
        decoder = find_decoder(model)
        resolver = (
            ModuleSpecResolver(decoder.mlp_spec)
            if decoder.mlp_spec
            else ModuleSpecResolver()
        )
        for layer in decoder.layers:
            resolved = resolver.resolve_mlp(layer)
            for _, proj in resolved.linear_modules():
                proj.weight.requires_grad_(True)

    logger.info(
        f"Running calibration pass (collect_grads={collect_grads}) over "
        f"{len(dataloader)} batches..."
    )

    try:
        for batch in tqdm(dataloader, desc="Calibration"):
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
            if collect_grads:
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

            if collect_grads:
                with ctx:
                    outputs = model(input_ids, **forward_kwargs)
                    outputs.loss.backward()
                hooks.accumulate_grads(model)
                model.zero_grad(set_to_none=True)
            else:
                with torch.no_grad(), ctx:
                    model(input_ids, **forward_kwargs)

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
