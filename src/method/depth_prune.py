"""Generic decoder depth pruning (Block Influence + exact greedy leave-one-out).

Supports both standard Llama/Mistral/GPT-2 stacks and hybrid attention models
like Qwen3.5 (GatedDeltaNet linear_attention + full_attention) by:
  1. Re-indexing all ``layer_idx`` attributes inside remaining layers.
  2. Updating ``num_hidden_layers`` (or ``n_layer``) in config / text_config.
  3. Slicing any per-layer config lists (e.g. ``layer_types``) to match kept layers.
"""

from logging import getLogger
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.calibration.runner import run_calibration
from src.eval.corpus import compute_topk_forward_kl
from src.model.locate import DecoderLocation, find_decoder

logger = getLogger()


def _replace_layer_list(decoder: DecoderLocation, new_layers: nn.ModuleList) -> None:
    """Attach ``new_layers`` back onto ``decoder.parent`` under its original attr."""
    attr = decoder.path.split(".")[-1]
    setattr(decoder.parent, attr, new_layers)
    decoder.layers = new_layers


def _reindex_layer_modules(layers: nn.ModuleList) -> None:
    """Update ``layer_idx`` on every submodule inside each kept decoder block."""
    for new_idx, layer in enumerate(layers):
        for sub in layer.modules():
            if hasattr(sub, "layer_idx") and isinstance(getattr(sub, "layer_idx"), int):
                sub.layer_idx = new_idx


def _update_config_depth(
    model: nn.Module,
    old_num_layers: int,
    keep_indices: Sequence[int],
) -> None:
    """Update layer count and slice per-layer config lists (e.g. layer_types)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return
    target = getattr(cfg, "text_config", None) or cfg
    new_num_layers = len(keep_indices)

    for attr in ("num_hidden_layers", "n_layer", "num_layers"):
        if hasattr(target, attr):
            setattr(target, attr, new_num_layers)

    # Slice any per-layer metadata lists (such as Qwen3.5's `layer_types`).
    for key, val in list(vars(target).items()):
        if isinstance(val, list) and len(val) == old_num_layers:
            setattr(target, key, [val[i] for i in keep_indices])


def prune_decoder_layers(
    model: nn.Module,
    drop_indices: Sequence[int],
) -> List[int]:
    """Permanently drop ``drop_indices`` from the model's decoder stack.

    Returns the sorted list of original layer indices that were kept.
    """
    decoder = find_decoder(model)
    old_n = len(decoder.layers)
    drop_set = set(int(i) for i in drop_indices)
    if not drop_set:
        return list(range(old_n))
    if any(i < 0 or i >= old_n for i in drop_set):
        raise ValueError(f"drop_indices {sorted(drop_set)} out of range for {old_n} layers.")
    if len(drop_set) >= old_n:
        raise ValueError("Cannot drop all decoder layers.")

    keep_indices = [i for i in range(old_n) if i not in drop_set]
    new_layers = nn.ModuleList([decoder.layers[i] for i in keep_indices])
    _replace_layer_list(decoder, new_layers)
    _reindex_layer_modules(new_layers)
    _update_config_depth(model, old_n, keep_indices)
    return keep_indices


def _cache_ref_distributions(
    model: nn.Module,
    batches: List[dict],
    device: str,
    top_k: int = 128,
) -> List[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Cache top-K reference distributions for exact KL leave-one-out scoring."""
    refs = []
    with torch.no_grad():
        for batch in batches:
            input_ids = batch["input_ids"].to(device)
            attention_mask = (
                batch["attention_mask"].to(device)
                if batch["attention_mask"] is not None
                else None
            )
            out = model(
                input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            shift_logits = out.logits[:, :-1, :].contiguous()
            if attention_mask is not None:
                valid = attention_mask[:, 1:].contiguous().bool()
                shift_logits = shift_logits[valid]
            else:
                shift_logits = shift_logits.view(-1, shift_logits.size(-1))
            probs = F.softmax(shift_logits.float(), dim=-1)
            k = min(top_k, probs.size(-1))
            top_p, top_i = torch.topk(probs, k=k, dim=-1)
            tail_p = (1.0 - top_p.sum(dim=-1)).clamp_min(0.0)
            refs.append((top_i.cpu(), top_p.cpu(), tail_p.cpu()))
    return refs


def _eval_kl_to_ref(
    model: nn.Module,
    batches: List[dict],
    refs: List[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: str,
) -> float:
    """Evaluate average forward KL D_KL(P_ref || P_bypass) across cached batches."""
    kl_sum = 0.0
    tok_sum = 0
    with torch.no_grad():
        for batch, (t_idx, t_p, t_tail) in zip(batches, refs):
            if t_idx.numel() == 0:
                continue
            input_ids = batch["input_ids"].to(device)
            attention_mask = (
                batch["attention_mask"].to(device)
                if batch["attention_mask"] is not None
                else None
            )
            out = model(
                input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            shift_logits = out.logits[:, :-1, :].contiguous()
            if attention_mask is not None:
                valid = attention_mask[:, 1:].contiguous().bool()
                shift_logits = shift_logits[valid]
            else:
                shift_logits = shift_logits.view(-1, shift_logits.size(-1))
            kl = compute_topk_forward_kl(shift_logits, t_idx, t_p, t_tail)
            kl_sum += float(kl.sum().item())
            tok_sum += int(kl.numel())
    return kl_sum / max(tok_sum, 1)


def _make_bypass_hook():
    """Forward hook that turns a decoder layer into an identity pass-through."""

    def bypass(module: nn.Module, inputs, output):
        hidden_in = inputs[0]
        if isinstance(output, tuple):
            return (hidden_in,) + output[1:]
        return hidden_in

    return bypass


def _collect_eval_batches(dataloader: DataLoader, max_batches: int) -> List[dict]:
    batches = []
    for i, batch in enumerate(dataloader):
        if i >= max_batches:
            break
        ids = batch["input_ids"]
        if ids.dim() == 3:
            ids = ids.squeeze(1)
        mask = batch.get("attention_mask")
        if mask is not None and mask.dim() == 3:
            mask = mask.squeeze(1)
        batches.append({"input_ids": ids.cpu(), "attention_mask": mask.cpu() if mask is not None else None})
    return batches


def prune_depth(
    model: nn.Module,
    dataloader: DataLoader,
    num_layers_to_prune: int,
    device: str = "cuda",
    strategy: str = "greedy_loss",
    protect_first: int = 1,
    protect_last: int = 1,
    shortlist_k: int = 10,
    eval_batches: int = 8,
) -> List[int]:
    """Iteratively select and drop ``num_layers_to_prune`` decoder layers.

    Strategies:
      * ``"greedy_loss"`` (recommended): shortlists top-K lowest Block Influence
        layers, evaluates exact leave-one-out LM loss via a zero-copy bypass
        hook, drops the single least-damaging layer, and repeats.
      * ``"iterative_bi"``: recomputes Block Influence after each single drop.
      * ``"bi"``: one-shot Block Influence (drops lowest BI layers in one pass).

    Returns the list of original layer indices that were dropped (in drop order).
    """
    if num_layers_to_prune <= 0:
        return []

    decoder = find_decoder(model)
    orig_n = len(decoder.layers)
    if num_layers_to_prune >= orig_n - (protect_first + protect_last):
        raise ValueError(
            f"Cannot prune {num_layers_to_prune} layers from {orig_n} total "
            f"(protecting first {protect_first} and last {protect_last})."
        )

    was_training = model.training
    model.train(False)
    orig_indices = list(range(orig_n))
    dropped_orig_indices: List[int] = []

    try:
        if strategy == "bi":
            stats = run_calibration(
                model,
                dataloader,
                device=device,
                collect_block_influence=True,
                show_progress=False,
            )
            eligible = list(range(protect_first, orig_n - protect_last))
            ranked = sorted(eligible, key=lambda idx: stats.block_influence.get(idx, 1.0))
            to_drop = ranked[:num_layers_to_prune]
            logger.info(
                "Depth pruning (bi): dropping layers %s (BI=%s)",
                to_drop,
                [round(stats.block_influence.get(i, 1.0), 4) for i in to_drop],
            )
            prune_decoder_layers(model, to_drop)
            return to_drop

        cached_batches = (
            _collect_eval_batches(dataloader, max_batches=eval_batches)
            if strategy == "greedy_loss"
            else []
        )

        for step in range(num_layers_to_prune):
            cur_decoder = find_decoder(model)
            cur_n = len(cur_decoder.layers)
            eligible = list(range(protect_first, cur_n - protect_last))

            stats = run_calibration(
                model,
                dataloader,
                device=device,
                collect_block_influence=True,
                show_progress=False,
            )
            bi_ranked = sorted(eligible, key=lambda idx: stats.block_influence.get(idx, 1.0))

            if strategy == "iterative_bi":
                chosen_cur = bi_ranked[0]
                chosen_metric = f"BI={stats.block_influence.get(chosen_cur, 1.0):.4f}"
            elif strategy in {"greedy_loss", "greedy_kl"}:
                refs = _cache_ref_distributions(model, cached_batches, device=device)
                shortlist = bi_ranked[: min(shortlist_k, len(bi_ranked))]
                best_idx = shortlist[0]
                best_kl = float("inf")
                for cand in shortlist:
                    handle = cur_decoder.layers[cand].register_forward_hook(_make_bypass_hook())
                    try:
                        cand_kl = _eval_kl_to_ref(model, cached_batches, refs, device=device)
                    finally:
                        handle.remove()
                    if cand_kl < best_kl:
                        best_kl = cand_kl
                        best_idx = cand
                chosen_cur = best_idx
                chosen_metric = (
                    f"KL={best_kl:.4f}, BI={stats.block_influence.get(chosen_cur, 1.0):.4f}"
                )
            else:
                raise ValueError(f"Unknown depth_prune_strategy: {strategy}")

            orig_id = orig_indices.pop(chosen_cur)
            dropped_orig_indices.append(orig_id)
            logger.info(
                "Depth prune step %d/%d (%s): dropping cur_layer=%d (orig_layer=%d, %s)",
                step + 1,
                num_layers_to_prune,
                strategy,
                chosen_cur,
                orig_id,
                chosen_metric,
            )
            prune_decoder_layers(model, [chosen_cur])
            if device == "cuda":
                torch.cuda.empty_cache()
    finally:
        if was_training:
            model.train(True)

    return dropped_orig_indices
