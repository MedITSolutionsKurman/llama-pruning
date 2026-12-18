"""Multi-sample held-out corpus evaluator (Perplexity, Forward KL, Top-1, Hidden Cosine).

Replaces single-prompt heuristics with statistically meaningful evaluation over
a held-out corpus (e.g. WikiText-2 and/or a held-out SFT domain split).

Teacher distributions are cached BEFORE in-place pruning using compact top-K
probability + residual-tail representation so memory stays tiny even for
150k-vocab LLMs while keeping forward KL accurate to ~1e-4.
"""

import math
from dataclasses import dataclass
from logging import getLogger
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizer

from src.config.prune_eval_config import PruneEvalConfig

logger = getLogger()


@dataclass
class CorpusEvalMetrics:
    n_tokens: int
    original_loss: float
    original_ppl: float
    pruned_loss: float
    pruned_ppl: float
    ppl_delta: float
    ppl_ratio: float
    forward_kl: float
    top1_agreement: float
    hidden_cosine: Optional[float] = None


@dataclass
class _CachedEvalBatch:
    top_indices: torch.Tensor        # [N_valid, K] int32 on CPU
    top_probs: torch.Tensor          # [N_valid, K] float32 on CPU
    tail_prob: torch.Tensor          # [N_valid] float32 on CPU
    top1_ids: torch.Tensor           # [N_valid] int32 on CPU
    last_hidden_norm: Optional[torch.Tensor] = None  # [N_valid, H] float16 on CPU


def _extract_shifted_valid(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return shifted next-token (logits, targets, valid_mask) flattened over batch/seq."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    if attention_mask is not None:
        valid = attention_mask[:, 1:].contiguous().bool()
    else:
        valid = torch.ones_like(shift_labels, dtype=torch.bool)
    return shift_logits[valid], shift_labels[valid], valid


def compute_topk_forward_kl(
    student_logits: torch.Tensor,
    teacher_top_indices: torch.Tensor,
    teacher_top_probs: torch.Tensor,
    teacher_tail_prob: torch.Tensor,
    temperature: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute per-token forward KL D_KL(P_teacher || P_student) from cached top-K."""
    log_q = F.log_softmax(student_logits.float() / temperature, dim=-1)
    idx = teacher_top_indices.to(device=log_q.device, dtype=torch.long)
    p_top = teacher_top_probs.to(device=log_q.device, dtype=torch.float32)
    p_tail = teacher_tail_prob.to(device=log_q.device, dtype=torch.float32)

    log_q_top = log_q.gather(dim=-1, index=idx)
    kl_top = (p_top * (torch.log(p_top.clamp_min(eps)) - log_q_top)).sum(dim=-1)

    q_top_sum = torch.exp(log_q_top).sum(dim=-1).clamp(max=1.0 - eps)
    q_tail = (1.0 - q_top_sum).clamp_min(eps)
    kl_tail = torch.where(
        p_tail > eps,
        p_tail * (torch.log(p_tail.clamp_min(eps)) - torch.log(q_tail)),
        torch.zeros_like(p_tail),
    )
    return (kl_top + kl_tail).clamp_min(0.0)


def build_eval_dataloader(
    eval_config: PruneEvalConfig,
    tokenizer: PreTrainedTokenizer,
) -> DataLoader:
    """Tokenize ``eval_config.eval_dataset`` into a DataLoader for CorpusEvaluator."""
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    ds = eval_config.eval_dataset
    max_length = eval_config.eval_max_length or 128
    batch_size = eval_config.eval_batch_size or 1

    if not eval_config.apply_chat_template:
        tokens = ds.map(
            lambda x: tokenizer(
                x["text"],
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
                padding="max_length",
            ),
            remove_columns=[c for c in ds.column_names if c != "conversations"],
        )
    else:
        if "messages" in ds.column_names and "conversations" not in ds.column_names:
            ds = ds.rename_column("messages", "conversations")
        tokens = ds.map(
            lambda x: tokenizer.apply_chat_template(
                x["conversations"],
                tokenize=True,
                add_generation_prompt=False,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
                return_dict=True,
                padding="max_length",
            ),
            remove_columns=[c for c in ds.column_names if c != "conversations"],
        )

    tokens = tokens.with_format("torch")
    return DataLoader(
        tokens.select_columns(["input_ids", "attention_mask"]),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )


class CorpusEvaluator:
    """Evaluates original vs. pruned model over a multi-sample held-out corpus."""

    def __init__(
        self,
        dataloader: DataLoader,
        device: str = "cuda",
        top_k: int = 128,
        compute_hidden_cosine: bool = True,
    ):
        self.dataloader = dataloader
        self.device = device
        self.top_k = top_k
        self.compute_hidden_cosine = compute_hidden_cosine

        self._cached_batches: List[_CachedEvalBatch] = []
        self._orig_nll_sum: float = 0.0
        self._orig_tokens: int = 0

    def cache_original(self, model: nn.Module) -> float:
        """Run the unpruned model on the eval corpus and cache compact teacher stats."""
        was_training = model.training
        model.train(False)
        self._cached_batches.clear()
        self._orig_nll_sum = 0.0
        self._orig_tokens = 0

        try:
            with torch.no_grad():
                for batch in tqdm(self.dataloader, desc="Eval (original)"):
                    input_ids = batch["input_ids"]
                    if input_ids.dim() == 3:
                        input_ids = input_ids.squeeze(1)
                    input_ids = input_ids.to(self.device)

                    attention_mask = batch.get("attention_mask")
                    if attention_mask is not None:
                        if attention_mask.dim() == 3:
                            attention_mask = attention_mask.squeeze(1)
                        attention_mask = attention_mask.to(self.device)

                    out = model(
                        input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=self.compute_hidden_cosine,
                        return_dict=True,
                    )
                    valid_logits, valid_targets, valid_mask = _extract_shifted_valid(
                        out.logits, input_ids, attention_mask
                    )
                    if valid_logits.numel() == 0:
                        self._cached_batches.append(
                            _CachedEvalBatch(
                                top_indices=torch.empty((0, 1), dtype=torch.int32),
                                top_probs=torch.empty((0, 1), dtype=torch.float32),
                                tail_prob=torch.empty((0,), dtype=torch.float32),
                                top1_ids=torch.empty((0,), dtype=torch.int32),
                            )
                        )
                        continue

                    nll = F.cross_entropy(
                        valid_logits.float(), valid_targets, reduction="sum"
                    )
                    self._orig_nll_sum += float(nll.item())
                    self._orig_tokens += int(valid_targets.numel())

                    probs = F.softmax(valid_logits.float(), dim=-1)
                    k = min(self.top_k, probs.size(-1))
                    top_p, top_i = torch.topk(probs, k=k, dim=-1)
                    tail_p = (1.0 - top_p.sum(dim=-1)).clamp_min(0.0)

                    h_norm = None
                    if self.compute_hidden_cosine and out.hidden_states is not None:
                        last_h = out.hidden_states[-1][:, :-1, :][valid_mask].float()
                        h_norm = F.normalize(last_h, p=2, dim=-1).to(
                            device="cpu", dtype=torch.float16
                        )

                    self._cached_batches.append(
                        _CachedEvalBatch(
                            top_indices=top_i.to(device="cpu", dtype=torch.int32),
                            top_probs=top_p.cpu(),
                            tail_prob=tail_p.cpu(),
                            top1_ids=top_i[:, 0].to(device="cpu", dtype=torch.int32),
                            last_hidden_norm=h_norm,
                        )
                    )
                    if self.device == "cuda":
                        del out, valid_logits, probs
                        torch.cuda.empty_cache()
        finally:
            if was_training:
                model.train(True)

        orig_loss = self._orig_nll_sum / max(self._orig_tokens, 1)
        orig_ppl = math.exp(min(orig_loss, 50.0))
        logger.info(
            f"Original corpus eval ({self._orig_tokens} tokens): "
            f"loss={orig_loss:.4f}, ppl={orig_ppl:.2f}"
        )
        return orig_ppl

    def evaluate_pruned(self, pruned_model: nn.Module) -> CorpusEvalMetrics:
        """Evaluate the pruned model against cached original targets."""
        if not self._cached_batches:
            raise ValueError("Call cache_original(model) before evaluate_pruned().")

        was_training = pruned_model.training
        pruned_model.train(False)

        pruned_nll_sum = 0.0
        kl_sum = 0.0
        agree_sum = 0
        total_tokens = 0
        cos_sum = 0.0
        cos_tokens = 0

        try:
            with torch.no_grad():
                for batch, cached in tqdm(
                    zip(self.dataloader, self._cached_batches),
                    total=len(self._cached_batches),
                    desc="Eval (pruned)",
                ):
                    if cached.top1_ids.numel() == 0:
                        continue

                    input_ids = batch["input_ids"]
                    if input_ids.dim() == 3:
                        input_ids = input_ids.squeeze(1)
                    input_ids = input_ids.to(self.device)

                    attention_mask = batch.get("attention_mask")
                    if attention_mask is not None:
                        if attention_mask.dim() == 3:
                            attention_mask = attention_mask.squeeze(1)
                        attention_mask = attention_mask.to(self.device)

                    out = pruned_model(
                        input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=self.compute_hidden_cosine,
                        return_dict=True,
                    )
                    valid_logits, valid_targets, valid_mask = _extract_shifted_valid(
                        out.logits, input_ids, attention_mask
                    )
                    n_tok = int(valid_targets.numel())
                    if n_tok == 0:
                        continue

                    nll = F.cross_entropy(
                        valid_logits.float(), valid_targets, reduction="sum"
                    )
                    pruned_nll_sum += float(nll.item())

                    kl = compute_topk_forward_kl(
                        student_logits=valid_logits,
                        teacher_top_indices=cached.top_indices,
                        teacher_top_probs=cached.top_probs,
                        teacher_tail_prob=cached.tail_prob,
                    )
                    kl_sum += float(kl.sum().item())

                    pruned_top1 = valid_logits.argmax(dim=-1).cpu().to(torch.int32)
                    agree_sum += int((pruned_top1 == cached.top1_ids).sum().item())
                    total_tokens += n_tok

                    if (
                        self.compute_hidden_cosine
                        and cached.last_hidden_norm is not None
                        and out.hidden_states is not None
                    ):
                        last_h = out.hidden_states[-1][:, :-1, :][valid_mask].float()
                        p_norm = F.normalize(last_h, p=2, dim=-1)
                        o_norm = cached.last_hidden_norm.to(
                            device=p_norm.device, dtype=torch.float32
                        )
                        cos_sum += float((p_norm * o_norm).sum(dim=-1).sum().item())
                        cos_tokens += n_tok
                    if self.device == "cuda":
                        del out, valid_logits
                        torch.cuda.empty_cache()
        finally:
            if was_training:
                pruned_model.train(True)

        orig_loss = self._orig_nll_sum / max(self._orig_tokens, 1)
        pruned_loss = pruned_nll_sum / max(total_tokens, 1)
        orig_ppl = math.exp(min(orig_loss, 50.0))
        pruned_ppl = math.exp(min(pruned_loss, 50.0))

        metrics = CorpusEvalMetrics(
            n_tokens=total_tokens,
            original_loss=orig_loss,
            original_ppl=orig_ppl,
            pruned_loss=pruned_loss,
            pruned_ppl=pruned_ppl,
            ppl_delta=pruned_ppl - orig_ppl,
            ppl_ratio=pruned_ppl / max(orig_ppl, 1e-8),
            forward_kl=kl_sum / max(total_tokens, 1),
            top1_agreement=agree_sum / max(total_tokens, 1),
            hidden_cosine=(cos_sum / cos_tokens) if cos_tokens > 0 else None,
        )

        hc_str = (
            f" | Hidden cosine: {metrics.hidden_cosine:.4f}"
            if metrics.hidden_cosine is not None
            else ""
        )
        logger.info(
            f"\nCorpus Evaluation ({metrics.n_tokens} tokens):\n"
            f"  Original PPL: {metrics.original_ppl:.2f} (loss={metrics.original_loss:.4f})\n"
            f"  Pruned   PPL: {metrics.pruned_ppl:.2f} (loss={metrics.pruned_loss:.4f}, "
            f"delta={metrics.ppl_delta:+.2f}, ratio={metrics.ppl_ratio:.3f}x)\n"
            f"  Forward KL:   {metrics.forward_kl:.4f} | Top-1 agreement: {metrics.top1_agreement:.2%}{hc_str}\n"
        )
        return metrics
