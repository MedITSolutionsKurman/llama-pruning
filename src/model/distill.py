"""Minitron-style logit Knowledge Distillation recovery for pruned models.

Before pruning modifies the model in-place, ``cache_teacher_logits`` captures
compact top-K teacher probability distributions (plus residual tail mass) on
CPU RAM (<10 MB for typical recovery batches) so recovery training requires
ZERO extra GPU VRAM for a teacher copy.

During recovery, ``train_kd`` minimizes:
    L = alpha * T^2 * D_KL(P_teacher(T) || P_student(T)) + (1 - alpha) * L_CE
over all non-padded (and post-generation-prompt, when chat-templated) tokens.
"""

from dataclasses import dataclass
from logging import getLogger
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import PreTrainedModel, get_linear_schedule_with_warmup

from src.config.prune_ft_config import PruneFTConfig
from src.config.prune_ft_method import PruneFTMethod
from src.eval.corpus import compute_topk_forward_kl
from src.model.locate import find_decoder
from src.model.module_spec import ModuleSpecResolver

try:
    import bitsandbytes as bnb
except ImportError:
    bnb = None

logger = getLogger()


@dataclass
class CachedTeacherBatch:
    top_indices: torch.Tensor  # [B, S-1, K] int32 on CPU
    top_probs: torch.Tensor    # [B, S-1, K] float32 on CPU
    tail_prob: torch.Tensor    # [B, S-1] float32 on CPU


def cache_teacher_logits(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
    top_k: int = 128,
    temperature: float = 1.0,
) -> List[CachedTeacherBatch]:
    """Run the unpruned teacher once over ``dataloader`` and cache top-K probs on CPU."""
    was_training = model.training
    model.train(False)
    cache: List[CachedTeacherBatch] = []

    logger.info(
        f"Caching teacher logits for KD recovery (top_k={top_k}, T={temperature}) "
        f"over {len(dataloader)} batches..."
    )

    try:
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Caching KD teacher"):
                input_ids = batch["input_ids"]
                if input_ids.dim() == 3:
                    input_ids = input_ids.squeeze(1)
                input_ids = input_ids.to(device)

                attention_mask = batch.get("attention_mask")
                if attention_mask is not None:
                    if attention_mask.dim() == 3:
                        attention_mask = attention_mask.squeeze(1)
                    attention_mask = attention_mask.to(device)

                out = model(
                    input_ids,
                    attention_mask=attention_mask,
                    return_dict=True,
                )
                shift_logits = out.logits[:, :-1, :].float() / temperature
                probs = F.softmax(shift_logits, dim=-1)
                k = min(top_k, probs.size(-1))
                top_p, top_i = torch.topk(probs, k=k, dim=-1)
                tail_p = (1.0 - top_p.sum(dim=-1)).clamp_min(0.0)

                cache.append(
                    CachedTeacherBatch(
                        top_indices=top_i.to(device="cpu", dtype=torch.int32),
                        top_probs=top_p.cpu(),
                        tail_prob=tail_p.cpu(),
                    )
                )
    finally:
        if was_training:
            model.train(True)

    return cache


def _build_loss_mask(
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    generation_prompt: Optional[List[int]],
) -> torch.Tensor:
    """Return boolean mask [B, S-1] indicating valid shifted next-token targets."""
    bsz, seq_len = input_ids.shape
    mask = (
        attention_mask[:, 1:].bool().clone()
        if attention_mask is not None
        else torch.ones((bsz, seq_len - 1), dtype=torch.bool, device=input_ids.device)
    )
    if generation_prompt is not None and len(generation_prompt) > 0:
        gp = torch.tensor(generation_prompt, dtype=input_ids.dtype, device=input_ids.device)
        gp_len = gp.numel()
        for row_idx in range(bsz):
            seq = input_ids[row_idx]
            match_pos = -1
            for pos in range(seq.numel() - gp_len, -1, -1):
                if torch.equal(seq[pos : pos + gp_len], gp):
                    match_pos = pos + gp_len
                    break
            if match_pos > 1:
                # Shifted targets correspond to input_ids[:, 1:].
                mask[row_idx, : match_pos - 1] = False
    return mask


def train_kd(
    model: PreTrainedModel,
    dataloader: DataLoader,
    teacher_cache: List[CachedTeacherBatch],
    config: PruneFTConfig,
    device: str = "cuda",
    generation_prompt: Optional[List[int]] = None,
) -> PreTrainedModel:
    """Recover pruned model accuracy using Minitron-style logit KD + CE loss."""
    logger.info("Running Minitron-style Knowledge Distillation recovery...")

    lr = float(config.train_learning_rate)
    weight_decay = config.train_weight_decay
    accum_steps = max(1, int(config.train_accumulation_steps or 1))
    num_epochs = int(config.train_epochs or 1)
    num_steps = len(dataloader) * num_epochs
    warmup_steps = (
        int(0.1 * num_steps)
        if config.train_warmup_steps >= num_steps
        else config.train_warmup_steps
    )
    temperature = float(config.kd_temperature)
    alpha = float(config.kd_alpha)

    if config.method == PruneFTMethod.KD_FULL:
        model.requires_grad_(True)
    else:
        model.requires_grad_(False)
        decoder = find_decoder(model)
        resolver = (
            ModuleSpecResolver(decoder.mlp_spec)
            if decoder.mlp_spec
            else ModuleSpecResolver()
        )
        for layer in decoder.layers:
            resolver.resolve_container(layer).requires_grad_(True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if bnb is not None and device == "cuda":
        optimizer = bnb.optim.AdamW8bit(
            trainable_params, lr=lr, weight_decay=weight_decay
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params, lr=lr, weight_decay=weight_decay
        )

    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_steps
    )

    logger.info(
        f"KD recovery: method={config.method}, alpha={alpha}, T={temperature}, "
        f"trainable_params={sum(p.numel() for p in trainable_params)}"
    )

    model.train()
    for epoch in range(num_epochs):
        logger.info(f"KD Epoch {epoch + 1}/{num_epochs}")
        step_bar = tqdm(
            enumerate(zip(dataloader, teacher_cache)),
            total=len(dataloader),
            desc="KD Recovery",
        )
        cumulative_loss = 0.0

        for i, (batch, cached) in step_bar:
            input_ids = batch["input_ids"]
            if input_ids.dim() == 3:
                input_ids = input_ids.squeeze(1)
            input_ids = input_ids.to(device)

            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                if attention_mask.dim() == 3:
                    attention_mask = attention_mask.squeeze(1)
                attention_mask = attention_mask.to(device)

            valid_mask = _build_loss_mask(input_ids, attention_mask, generation_prompt)
            if not valid_mask.any():
                continue

            if device == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=model.dtype):
                    outputs = model(
                        input_ids, attention_mask=attention_mask, return_dict=True
                    )
            else:
                outputs = model(
                    input_ids, attention_mask=attention_mask, return_dict=True
                )

            shift_logits = outputs.logits[:, :-1, :][valid_mask]
            shift_targets = input_ids[:, 1:][valid_mask]

            # Gather cached teacher tensors at the same valid positions.
            mask_cpu = valid_mask.cpu()
            t_idx = cached.top_indices[mask_cpu]
            t_probs = cached.top_probs[mask_cpu]
            t_tail = cached.tail_prob[mask_cpu]

            kd_loss = compute_topk_forward_kl(
                student_logits=shift_logits,
                teacher_top_indices=t_idx,
                teacher_top_probs=t_probs,
                teacher_tail_prob=t_tail,
                temperature=temperature,
            ).mean() * (temperature ** 2)

            if alpha < 1.0:
                ce_loss = F.cross_entropy(shift_logits.float(), shift_targets)
                loss = alpha * kd_loss + (1.0 - alpha) * ce_loss
            else:
                loss = kd_loss

            (loss / accum_steps).backward()
            cumulative_loss += float(loss.item()) / accum_steps

            if (i + 1) % accum_steps == 0 or i == len(dataloader) - 1:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step_bar.set_postfix(
                    loss=f"{cumulative_loss:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}"
                )
                cumulative_loss = 0.0
                if device == "cuda":
                    torch.cuda.empty_cache()

    logger.info("KD recovery completed.")
    return model
