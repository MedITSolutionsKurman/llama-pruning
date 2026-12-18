from dataclasses import dataclass
from src.model.generate import get_output
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Optional
from logging import getLogger

logger = getLogger()

import torch


@dataclass
class SimpleEvaluator:
    model: AutoModelForCausalLM
    pruned_model: AutoModelForCausalLM
    tokenizer: AutoTokenizer
    device: str = "cuda"
    apply_chat_template: bool = False
    max_new_tokens: int = 50
    quiet: bool = False

    original_logits: Optional[torch.Tensor] = None
    pruned_logits: Optional[torch.Tensor] = None
    original_hidden_states: Optional[torch.Tensor] = None
    pruned_hidden_states: Optional[torch.Tensor] = None

    def generate(
        self,
        prompt: str,
        is_pruned: bool = False,
    ) -> None:
        """
        Evaluate the model using the prompt.

        Args:
        - prompt: Prompt to evaluate the model.
        - is_pruned: If True, the pruned model will be used. (default: False)

        Returns:
        - response: Generated response.
        """

        if is_pruned:
            # Get sample output from the pruned model.
            logger.info("Generating output from the pruned model...")

            _, self.pruned_logits, self.pruned_hidden_states = get_output(
                prompt,
                self.pruned_model,
                self.tokenizer,
                device=self.device,
                apply_chat_template=self.apply_chat_template,
                max_new_tokens=self.max_new_tokens,
                quiet=self.quiet,
            )

        else:
            # Get sample output from the original model.
            logger.info("Generating output from the original model...")

            _, self.original_logits, self.original_hidden_states = get_output(
                prompt,
                self.model,
                self.tokenizer,
                device=self.device,
                apply_chat_template=self.apply_chat_template,
                max_new_tokens=self.max_new_tokens,
                quiet=self.quiet,
            )

    def evaluate(self) -> None:
        """
        Evaluate the model using the generated logits.

        Returns:
        - original_logits: Original logits.
        - pruned_logits: Pruned logits.
        """
        if self.original_logits is None:
            raise ValueError(
                "Original logits are missing. Run generate() method first."
            )

        if self.pruned_logits is None:
            raise ValueError("Pruned logits are missing. Run generate() method first.")

        logger.info("Evaluating the model...")

        # Calculate forward KL divergence D_KL(P_orig || P_pruned) over prompt tokens.
        diff = torch.nn.functional.kl_div(
            self.pruned_logits.float().log_softmax(dim=-1),
            self.original_logits.float().softmax(dim=-1),
            reduction="batchmean",
        ).item() / max(self.original_logits.size(1), 1)

        logger.info(f"\n\nForward KL divergence (prompt): {diff:.4f}\n")

        # Calculate token accuracy
        original_preds = self.original_logits.argmax(dim=-1)
        pruned_preds = self.pruned_logits.argmax(dim=-1)

        original_acc = (original_preds == pruned_preds).float().mean().item()

        logger.info(f"\n\nToken accuracy: {original_acc:.2f}\n")

        original_max = self.original_logits.max().item()
        pruned_max = self.pruned_logits.max().item()

        original_min = self.original_logits.min().item()
        pruned_min = self.pruned_logits.min().item()

        original_mean = self.original_logits.mean().item()
        pruned_mean = self.pruned_logits.mean().item()

        logger.info(
            f"\n\nLogits statistics:\nOriginal: Max: {original_max:.2f} | Min: {original_min:.2f} | Mean: {original_mean:.2f}\nPruned: Max: {pruned_max:.2f} | Min: {pruned_min:.2f} | Mean: {pruned_mean:.2f}\n"
        )

        # Compare final-layer hidden states via cosine similarity (more meaningful
        # than applying softmax/KL to unbounded residual stream vectors).
        hidden_cos = self.calculate_hidden_states_kl_div()

        logger.info(f"\n\nHidden states cosine similarity: {hidden_cos:.4f}\n")

    def calculate_hidden_states_kl_div(self, eps=1e-8):
        """Calculate mean cosine similarity between original and pruned final-layer
        hidden states, excluding padding."""
        original_mask = (self.original_hidden_states.abs().sum(-1) > eps)
        pruned_mask = (self.pruned_hidden_states.abs().sum(-1) > eps)

        min_size = min(original_mask.size(0), pruned_mask.size(0))
        valid_mask = original_mask[:min_size] & pruned_mask[:min_size]

        total_cos = 0.0
        total_valid_tokens = 0

        for step_idx in range(min_size):
            layer_orig = self.original_hidden_states[step_idx]
            layer_pruned = self.pruned_hidden_states[step_idx]
            layer_mask = valid_mask[step_idx]

            if layer_mask.any():
                orig_valid = layer_orig[layer_mask].float()
                pruned_valid = layer_pruned[layer_mask].float()
                cos = torch.nn.functional.cosine_similarity(
                    orig_valid, pruned_valid, dim=-1
                )
                total_cos += float(cos.sum().item())
                total_valid_tokens += int(layer_mask.sum().item())

        return total_cos / (total_valid_tokens + eps)