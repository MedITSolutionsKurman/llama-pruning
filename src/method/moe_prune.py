"""MoE expert saliency calibration (REAP) and in-place structural pruning.

Implements Router-weighted Expert Activation Pruning (REAP):
    REAP[l, e]    = sum_{t: e in top-k(t)} w_{l,e}(t) * ||E_{l,e}(x_t)||_2
    REAP_L2[l, e] = sqrt(sum_{t: e in top-k(t)} (w_{l,e}(t) * ||E_{l,e}(x_t)||_2)^2)
    ROUTER[l, e]  = sum_{t: e in top-k(t)} w_{l,e}(t)
    FREQ[l, e]    = count(t: e in top-k(t))

Supports:
  * 3D fused experts (Inkling2LoopExperts, Qwen3MoeExperts, MixtralExperts) with
    zero duplicate matmuls by instrumenting the per-expert loop in-place during
    calibration and restoring original forward methods afterwards.
  * nn.ModuleList experts via forward hooks on router + individual experts.
  * Looped transformers (e.g., Inkling-2-Mini middle core running 3 passes): every
    loop pass automatically accumulates into the shared physical layer's statistics.
  * Strict padding-token masking via ``attention_mask``.
"""

from dataclasses import dataclass
import types
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.method.moe_locate import (
    MoEExpertsKind,
    ResolvedMoELayer,
    find_moe_layers,
    update_config_num_experts,
)


@dataclass
class MoEExpertStats:
    """Accumulated calibration statistics for one physical MoE layer."""

    layer_idx: int
    num_experts: int
    freq: torch.Tensor
    router_mass: torch.Tensor
    reap: torch.Tensor
    reap_sq: torch.Tensor
    calls: int = 0
    tokens_seen: int = 0

    @classmethod
    def zeros(cls, layer_idx: int, num_experts: int) -> "MoEExpertStats":
        return cls(
            layer_idx=layer_idx,
            num_experts=num_experts,
            freq=torch.zeros(num_experts, dtype=torch.float64),
            router_mass=torch.zeros(num_experts, dtype=torch.float64),
            reap=torch.zeros(num_experts, dtype=torch.float64),
            reap_sq=torch.zeros(num_experts, dtype=torch.float64),
        )

    def reap_l2(self) -> torch.Tensor:
        return torch.sqrt(self.reap_sq.clamp(min=0.0))

    def score(self, metric: str = "reap") -> torch.Tensor:
        m = metric.lower()
        if m == "reap":
            return self.reap.clone()
        if m == "reap_l2":
            return self.reap_l2()
        if m == "reap_hybrid":
            r1 = self.reap / (self.reap.mean() + 1e-12)
            r2_raw = self.reap_l2()
            r2 = r2_raw / (r2_raw.mean() + 1e-12)
            return 0.65 * r1 + 0.35 * r2
        if m == "router_mass":
            return self.router_mass.clone()
        if m == "frequency":
            return self.freq.clone()
        raise ValueError(
            f"Unsupported MoE pruning metric '{metric}'. "
            "Expected one of: reap, reap_l2, reap_hybrid, router_mass, frequency."
        )


def _extract_batch_tensors(batch) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if isinstance(batch, dict):
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask", None)
    else:
        input_ids = batch
        attention_mask = None
    if input_ids.ndim == 3 and input_ids.shape[1] == 1:
        input_ids = input_ids.squeeze(1)
    if attention_mask is not None and attention_mask.ndim == 3 and attention_mask.shape[1] == 1:
        attention_mask = attention_mask.squeeze(1)
    return input_ids, attention_mask


def _apply_fused_gate(experts: nn.Module, gate_up_out: torch.Tensor) -> torch.Tensor:
    if hasattr(experts, "_apply_gate"):
        return experts._apply_gate(gate_up_out)
    gate, up = gate_up_out.chunk(2, dim=-1)
    act_fn = getattr(experts, "act_fn", F.silu)
    return act_fn(gate) * up


def _make_fused_3d_instrumented_forward(
    stats: MoEExpertStats,
    mask_holder: List[Optional[torch.Tensor]],
):
    """Build a drop-in instrumented forward for 3D fused expert modules.

    Computes exact expert outputs once (identical numerics to HF) while recording
    per-expert frequency, router mass, REAP (L1 sum of weighted output norms),
    and REAP_L2 (L2 energy of weighted output norms) on non-padding tokens.
    """

    def instrumented_forward(
        self: nn.Module,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        num_experts = int(self.num_experts)

        flat_mask = mask_holder[0]
        if flat_mask is not None and flat_mask.numel() == hidden_states.shape[0]:
            valid_mask = flat_mask.to(device=hidden_states.device, dtype=torch.bool)
        else:
            valid_mask = None

        stats.calls += 1
        stats.tokens_seen += (
            int(valid_mask.sum().item()) if valid_mask is not None else int(hidden_states.shape[0])
        )

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx_t in expert_hit:
            expert_idx = int(expert_idx_t[0].item())
            if expert_idx == num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate_up_out = F.linear(current_state, self.gate_up_proj[expert_idx])
            activated = _apply_fused_gate(self, gate_up_out)
            expert_out = F.linear(activated, self.down_proj[expert_idx])
            weights = top_k_weights[token_idx, top_k_pos]
            weighted_out = expert_out * weights.unsqueeze(-1)
            final_hidden_states.index_add_(
                0, token_idx, weighted_out.to(final_hidden_states.dtype)
            )

            with torch.no_grad():
                if valid_mask is not None:
                    keep = valid_mask[token_idx]
                    if not keep.any():
                        continue
                    w_valid = weights[keep].float()
                    out_norms = weighted_out[keep].float().norm(p=2, dim=-1)
                else:
                    w_valid = weights.float()
                    out_norms = weighted_out.float().norm(p=2, dim=-1)

                stats.freq[expert_idx] += float(w_valid.numel())
                stats.router_mass[expert_idx] += float(w_valid.sum().item())
                stats.reap[expert_idx] += float(out_norms.sum().item())
                stats.reap_sq[expert_idx] += float((out_norms * out_norms).sum().item())

        return final_hidden_states.to(hidden_states.dtype)

    return instrumented_forward


def _parse_router_output(router_out) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract (routing_weights, selected_experts) from common router outputs."""
    if isinstance(router_out, tuple):
        if len(router_out) == 3:
            # (logits, routing_weights, selected_experts)
            _, weights, indices = router_out
            return weights, indices
        if len(router_out) == 2:
            a, b = router_out
            if a.dtype in (torch.int32, torch.int64, torch.int16):
                return b, a
            return a, b
    raise ValueError("Unsupported router output format for ModuleList MoE hook")


@torch.no_grad()
def collect_moe_expert_stats(
    model: nn.Module,
    dataloader: Iterable,
    moe_layers: Optional[List[ResolvedMoELayer]] = None,
    max_batches: Optional[int] = None,
    show_progress: bool = True,
) -> Dict[int, MoEExpertStats]:
    """Run calibration batches through ``model`` and collect per-expert REAP stats."""
    if moe_layers is None:
        moe_layers = find_moe_layers(model)

    was_training = model.training
    model.eval()

    stats_by_layer: Dict[int, MoEExpertStats] = {
        m.layer_idx: MoEExpertStats.zeros(m.layer_idx, m.num_experts) for m in moe_layers
    }
    mask_holder: List[Optional[torch.Tensor]] = [None]
    saved_forwards: List[Tuple[nn.Module, str, object]] = []
    handles: List[torch.utils.hooks.RemovableHandle] = []

    # Per-layer latest router state for ModuleList MoE blocks.
    latest_routing: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    for m in moe_layers:
        st = stats_by_layer[m.layer_idx]
        if m.kind == MoEExpertsKind.FUSED_3D:
            # Preserve accelerate AlignDevicesHook (which stores the wrapped forward in _old_forward).
            fwd_attr = "_old_forward" if hasattr(m.experts, "_old_forward") else "forward"
            orig_fwd = getattr(m.experts, fwd_attr)
            saved_forwards.append((m.experts, fwd_attr, orig_fwd))
            new_fwd = _make_fused_3d_instrumented_forward(st, mask_holder)
            setattr(m.experts, fwd_attr, types.MethodType(new_fwd, m.experts))
        else:
            layer_idx = m.layer_idx

            def _router_hook(_mod, _inp, out, lidx=layer_idx, lstats=st):
                w, idx = _parse_router_output(out)
                latest_routing[lidx] = (w.detach(), idx.detach())
                lstats.calls += 1
                fm = mask_holder[0]
                if fm is not None and fm.numel() == idx.shape[0]:
                    valid = fm.to(device=idx.device, dtype=torch.bool)
                    lstats.tokens_seen += int(valid.sum().item())
                    idx_v = idx[valid]
                    w_v = w[valid].float()
                else:
                    lstats.tokens_seen += int(idx.shape[0])
                    idx_v = idx
                    w_v = w.float()
                flat_idx = idx_v.reshape(-1).cpu()
                flat_w = w_v.reshape(-1).cpu().to(torch.float64)
                lstats.freq.index_add_(
                    0, flat_idx, torch.ones_like(flat_w, dtype=torch.float64)
                )
                lstats.router_mass.index_add_(0, flat_idx, flat_w)

            handles.append(m.router.register_forward_hook(_router_hook))

            for e_idx, expert_mod in enumerate(m.experts):
                def _expert_hook(_mod, _inp, out, lidx=layer_idx, eidx=e_idx, lstats=st):
                    if out is None or out.numel() == 0:
                        return
                    out_t = out[0] if isinstance(out, tuple) else out
                    norms = out_t.detach().float().reshape(-1, out_t.shape[-1]).norm(p=2, dim=-1)
                    routing = latest_routing.get(lidx)
                    if routing is not None:
                        rw, ridx = routing
                        fm = mask_holder[0]
                        if fm is not None and fm.numel() == ridx.shape[0]:
                            valid = fm.to(device=ridx.device, dtype=torch.bool)
                            match = (ridx == eidx) & valid.unsqueeze(-1)
                        else:
                            match = ridx == eidx
                        matched_w = rw[match].float()
                        if matched_w.numel() == norms.numel():
                            weighted_norms = norms * matched_w.to(norms.device)
                        else:
                            mean_w = matched_w.mean() if matched_w.numel() > 0 else 1.0
                            weighted_norms = norms * mean_w
                    else:
                        weighted_norms = norms
                    lstats.reap[eidx] += float(weighted_norms.sum().item())
                    lstats.reap_sq[eidx] += float((weighted_norms * weighted_norms).sum().item())

                handles.append(expert_mod.register_forward_hook(_expert_hook))

    try:
        # Determine input device cleanly (works with device_map="auto" or single device).
        embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        if embed is not None and hasattr(embed, "weight"):
            input_device = embed.weight.device
        else:
            input_device = next(model.parameters()).device

        iterator = dataloader
        if show_progress:
            total = max_batches if max_batches is not None else (
                len(dataloader) if hasattr(dataloader, "__len__") else None
            )
            iterator = tqdm(dataloader, total=total, desc="MoE REAP calibration")

        for step, batch in enumerate(iterator):
            if max_batches is not None and step >= max_batches:
                break
            input_ids, attention_mask = _extract_batch_tensors(batch)
            input_ids = input_ids.to(input_device)
            kwargs = {"input_ids": input_ids, "use_cache": False}
            if attention_mask is not None:
                attention_mask = attention_mask.to(input_device)
                kwargs["attention_mask"] = attention_mask
                mask_holder[0] = attention_mask.reshape(-1)
            else:
                mask_holder[0] = None

            model(**kwargs)
            if step == 0:
                bad = [
                    lidx
                    for lidx, st in sorted(stats_by_layer.items())
                    if not torch.isfinite(st.reap).all() or not torch.isfinite(st.router_mass).all()
                ]
                if bad:
                    raise RuntimeError(
                        f"Non-finite MoE REAP stats detected on batch 0 at layers {bad[:8]}. "
                        "Check device_map/offload hooks or input dtype."
                    )
    finally:
        mask_holder[0] = None
        for mod, fwd_attr, orig_fwd in saved_forwards:
            setattr(mod, fwd_attr, orig_fwd)
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    return stats_by_layer


def select_experts_to_keep(
    stats_by_layer: Dict[int, MoEExpertStats],
    kept_experts: int,
    metric: str = "reap",
    top_k: int = 1,
    extra_scores: Optional[Dict[int, torch.Tensor]] = None,
    extra_weight: float = 0.0,
) -> Dict[int, torch.Tensor]:
    """Select ``kept_experts`` sorted expert indices per layer by saliency."""
    if kept_experts < top_k:
        raise ValueError(
            f"kept_experts ({kept_experts}) must be >= top_k ({top_k})."
        )

    keep_map: Dict[int, torch.Tensor] = {}
    for layer_idx, st in sorted(stats_by_layer.items()):
        if kept_experts > st.num_experts:
            raise ValueError(
                f"Layer {layer_idx}: kept_experts ({kept_experts}) > num_experts ({st.num_experts})."
            )
        scores = st.score(metric).to(torch.float64)
        if extra_scores is not None and layer_idx in extra_scores and extra_weight != 0.0:
            ex = extra_scores[layer_idx].to(torch.float64)
            s_norm = scores / (scores.mean() + 1e-12)
            ex_norm = ex / (ex.mean() + 1e-12)
            scores = (1.0 - extra_weight) * s_norm + extra_weight * ex_norm

        top_idx = torch.topk(scores, k=kept_experts, largest=True, sorted=False).indices
        keep_map[layer_idx] = torch.sort(top_idx).values.to(torch.long)

    return keep_map


def prune_moe_model_inplace(
    model: nn.Module,
    keep_indices: Dict[int, torch.Tensor],
    moe_layers: Optional[List[ResolvedMoELayer]] = None,
) -> int:
    """Slice MoE experts and router weights in-place on an in-memory PyTorch model."""
    if moe_layers is None:
        moe_layers = find_moe_layers(model)

    kept_counts = set()
    for m in moe_layers:
        if m.layer_idx not in keep_indices:
            continue
        idx = keep_indices[m.layer_idx].to(torch.long)
        k = int(idx.numel())
        if k < m.top_k:
            raise ValueError(
                f"Layer {m.layer_idx}: cannot keep {k} experts < top_k ({m.top_k})."
            )
        kept_counts.add(k)

        # Slice router weights and optional bias / score correction buffer.
        rw = m.router.weight
        idx_r = idx.to(rw.device)
        m.router.weight = nn.Parameter(rw.data[idx_r].clone(), requires_grad=rw.requires_grad)
        if hasattr(m.router, "out_features"):
            m.router.out_features = k
        if hasattr(m.router, "num_experts"):
            m.router.num_experts = k

        if m.router_bias_attr is not None:
            rb = getattr(m.router, m.router_bias_attr)
            sliced_b = rb.data[idx.to(rb.device)].clone()
            if isinstance(rb, nn.Parameter):
                setattr(
                    m.router,
                    m.router_bias_attr,
                    nn.Parameter(sliced_b, requires_grad=rb.requires_grad),
                )
            else:
                m.router.register_buffer(m.router_bias_attr, sliced_b)

        # Slice experts.
        if m.kind == MoEExpertsKind.FUSED_3D:
            for attr in ("gate_up_proj", "down_proj", "w13_weight", "w2_weight"):
                param = getattr(m.experts, attr, None)
                if isinstance(param, torch.Tensor) and param.ndim == 3:
                    sliced = param.data[idx.to(param.device)].clone()
                    if isinstance(param, nn.Parameter):
                        setattr(m.experts, attr, nn.Parameter(sliced, requires_grad=param.requires_grad))
                    else:
                        setattr(m.experts, attr, sliced)
            if hasattr(m.experts, "num_experts"):
                m.experts.num_experts = k
        else:
            new_experts = nn.ModuleList([m.experts[int(i)] for i in idx.tolist()])
            setattr(m.moe_block, m.experts_attr, new_experts)

        if hasattr(m.moe_block, "num_experts"):
            m.moe_block.num_experts = k

    if len(kept_counts) == 1:
        new_count = next(iter(kept_counts))
        update_config_num_experts(model, new_count)
        return new_count
    return -1
