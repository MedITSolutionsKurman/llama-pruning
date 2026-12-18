from logging import getLogger
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.calibration.hooks import CalibrationHooks
from src.calibration.stats import CalibrationStats
from src.model.locate import find_decoder

logger = getLogger()


# Runs a forward (and optionally backward) pass over a calibration dataloader,
# returning per-projection statistics needed by data-aware scorers.
def run_calibration(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
    collect_grads: bool = False,
    autocast_dtype: Optional[torch.dtype] = None,
) -> CalibrationStats:
    hooks = CalibrationHooks(collect_grads=collect_grads)
    hooks.register(model)

    was_training = model.training
    model.train(False)  # switch to inference mode without using .eval() name
    if collect_grads:
        # Need W.grad to populate, so re-enable grads on linear weights only.
        decoder = find_decoder(model)
        for layer in decoder.layers:
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                getattr(layer.mlp, proj_name).weight.requires_grad_(True)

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

            forward_kwargs = dict(attention_mask=attention_mask, return_dict=True)
            if collect_grads:
                forward_kwargs["labels"] = input_ids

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
        if was_training:
            model.train(True)

    return hooks.stats


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False
