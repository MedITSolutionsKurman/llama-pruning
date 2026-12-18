"""Closed-form Ridge / OBS reconstruction and Optimal Brain Surgeon scoring.

Given the activation Gram matrix G = Z^T Z entering ``down_proj`` (where Z has
shape [N_tokens, intermediate_size]):

  * OBS leave-one-out saliency:
      S_k = ||W_down[:, k]||_2^2 / [(G + lambda I)^{-1}]_{kk}
    Penalizes redundant/collinear neurons whose signal can be absorbed by
    remaining neurons during Ridge reconstruction.

  * Closed-form Ridge compensation for ``down_proj``:
      min_{dW_K} || Z_K (W_K + dW_K)^T - (Z_K W_K^T + Z_R W_R^T) ||_F^2
                 + lambda || dW_K ||_F^2
      => dW_K^T = (G_KK + lambda I)^{-1} G_KR W_R^T
      => W_K_new = W_K + dW_K
"""

from typing import Optional

import torch


def _damped_cholesky(matrix: torch.Tensor, base_damping: float) -> torch.Tensor:
    """Factorize ``matrix + lambda * I`` with automatic damping escalation if needed."""
    n = matrix.size(0)
    diag_mean = matrix.diagonal().mean().item()
    if diag_mean <= 0.0:
        diag_mean = 1.0

    eye = torch.eye(n, dtype=matrix.dtype, device=matrix.device)
    damping = max(base_damping, 1e-6)
    for _ in range(6):
        lam = damping * diag_mean
        chol, info = torch.linalg.cholesky_ex(matrix + lam * eye)
        if int(info.item()) == 0:
            return chol
        damping *= 10.0

    # Last resort: heavily regularized identity-dominated Cholesky.
    return torch.linalg.cholesky(matrix + max(diag_mean, 1.0) * eye)


def compute_obs_importance(
    down_weight: torch.Tensor,
    gram: torch.Tensor,
    damping: float = 1e-2,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Optimal Brain Surgeon per-neuron saliency using G = Z^T Z.

    Returns a 1D float32 tensor of shape ``[intermediate_size]`` on ``down_weight.device``.
    Higher score = harder to reconstruct if pruned = keep.
    """
    device = down_weight.device
    w_col_sq = down_weight.float().pow(2).sum(dim=0)  # [I]

    g = gram.to(device=device, dtype=torch.float32)
    diag = g.diagonal()
    if diag.max().item() <= eps:
        # Degenerate calibration (all zeros) -> fall back to L2 weight magnitude.
        return torch.sqrt(w_col_sq.clamp_min(0.0))

    try:
        chol = _damped_cholesky(g, base_damping=damping)
        h_inv = torch.cholesky_inverse(chol)
        h_inv_diag = h_inv.diagonal().clamp_min(eps)
        # Square root keeps scale comparable to L2 output-energy scores.
        return torch.sqrt((w_col_sq / h_inv_diag).clamp_min(0.0))
    except RuntimeError:
        # Fallback to exact diagonal output energy ||z_k||_2 * ||w_k||_2.
        return torch.sqrt((w_col_sq * diag.clamp_min(0.0)).clamp_min(0.0))


def reconstruct_down_proj_ridge(
    down_weight: torch.Tensor,
    gram: torch.Tensor,
    keep_indices: torch.Tensor,
    remove_indices: torch.Tensor,
    damping: float = 1e-2,
) -> torch.Tensor:
    """Closed-form Ridge compensation of kept ``down_proj`` columns.

    Args:
        down_weight: Original down_proj weight of shape ``[H, I]``.
        gram: Activation Gram matrix ``Z^T Z`` of shape ``[I, I]``.
        keep_indices: 1D LongTensor of kept neuron indices (length k).
        remove_indices: 1D LongTensor of pruned neuron indices (length I - k).
        damping: Relative ridge regularization scaled by mean diag(G_KK).

    Returns:
        Compensated weight matrix of shape ``[H, k]`` on ``down_weight.device``.
    """
    orig_dtype = down_weight.dtype
    device = down_weight.device

    keep_idx = keep_indices.to(device=device, dtype=torch.long)
    rem_idx = remove_indices.to(device=device, dtype=torch.long)

    w_f = down_weight.float()
    w_k = w_f[:, keep_idx]  # [H, k]
    if rem_idx.numel() == 0:
        return w_k.to(dtype=orig_dtype)

    w_r = w_f[:, rem_idx]  # [H, r]
    g = gram.to(device=device, dtype=torch.float32)

    if g.diagonal().max().item() <= 1e-12:
        return w_k.to(dtype=orig_dtype)

    g_kk = g.index_select(0, keep_idx).index_select(1, keep_idx)  # [k, k]
    g_kr = g.index_select(0, keep_idx).index_select(1, rem_idx)   # [k, r]

    # Solve (G_KK + lambda I) @ delta_W_K^T = G_KR @ W_R^T
    rhs = g_kr @ w_r.t()  # [k, H]
    chol = _damped_cholesky(g_kk, base_damping=damping)
    delta_w_k_t = torch.cholesky_solve(rhs, chol)  # [k, H]
    w_k_new = w_k + delta_w_k_t.t()  # [H, k]

    return w_k_new.to(dtype=orig_dtype)


def relative_layer_sft_shift(
    current_weights: list[torch.Tensor],
    base_weights: list[Optional[torch.Tensor]],
    eps: float = 1e-8,
) -> float:
    """Compute Frobenius relative shift ||W_final - W_base||_F / ||W_base||_F."""
    diff_sq = 0.0
    base_sq = 0.0
    for curr, base in zip(current_weights, base_weights):
        if base is None:
            continue
        c_f = curr.detach().float().cpu()
        b_f = base.detach().float().cpu()
        diff_sq += float((c_f - b_f).pow(2).sum().item())
        base_sq += float(b_f.pow(2).sum().item())
    if base_sq <= eps:
        return 0.0
    return (diff_sq ** 0.5) / ((base_sq ** 0.5) + eps)
