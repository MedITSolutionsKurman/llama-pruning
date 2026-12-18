"""End-to-end verification tests for Phases 1, 2, and 3."""

import copy
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.calibration.runner import run_calibration
from src.config.prune_config import PruneConfig
from src.config.prune_ft_config import PruneFTConfig
from src.config.prune_ft_method import PruneFTMethod
from src.config.prune_method import PruneMethod
from src.eval.corpus import CorpusEvaluator, compute_topk_forward_kl
from src.func.update import update_model
from src.method.mk_prune import prune_mlp
from src.method.reconstruct import compute_obs_importance, reconstruct_down_proj_ridge
from src.method.scorers import get_scorer
from src.model.distill import cache_teacher_logits, train_kd
from src.model.locate import find_decoder
from src.model.module_spec import MLPArchitecture, ModuleSpecResolver


# -----------------------------------------------------------------------------
# Minimal synthetic Transformer models covering all 3 MLP architectures
# -----------------------------------------------------------------------------


class _FakeAttn(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        return self.o_proj(self.v_proj(x))


class _GatedSeparateMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=bias)
        self.up_proj = nn.Linear(hidden, inter, bias=bias)
        self.down_proj = nn.Linear(inter, hidden, bias=bias)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _GatedFusedMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, bias: bool = True):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden, 2 * inter, bias=bias)
        self.down_proj = nn.Linear(inter, hidden, bias=bias)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class _TwoLayerMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, bias: bool = True):
        super().__init__()
        self.c_fc = nn.Linear(hidden, inter, bias=bias)
        self.c_proj = nn.Linear(inter, hidden, bias=bias)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x)))


class _CustomNamedBlock(nn.Module):
    def __init__(self, hidden: int, inter: int, arch: MLPArchitecture, bias: bool = False):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = _FakeAttn(hidden)
        if arch == MLPArchitecture.GATED_SEPARATE:
            self.mlp = _GatedSeparateMLP(hidden, inter, bias=bias)
        elif arch == MLPArchitecture.GATED_FUSED:
            self.ffn = _GatedFusedMLP(hidden, inter, bias=bias)
        else:
            self.mlp = _TwoLayerMLP(hidden, inter, bias=bias)
        self._arch = arch

    def forward(self, x):
        h = x + self.self_attn(self.input_layernorm(x))
        sub = self.ffn if self._arch == MLPArchitecture.GATED_FUSED else self.mlp
        return h + sub(h)


class _TinyLM(nn.Module):
    def __init__(
        self,
        vocab: int = 64,
        hidden: int = 16,
        inter: int = 48,
        n_layers: int = 3,
        arch: MLPArchitecture = MLPArchitecture.GATED_SEPARATE,
        nested_vlm: bool = False,
        gpt2_style: bool = False,
        bias: bool = False,
    ):
        super().__init__()
        self.config = SimpleNamespace(intermediate_size=inter, torch_dtype=torch.float32)
        self.embed = nn.Embedding(vocab, hidden)
        blocks = nn.ModuleList(
            [_CustomNamedBlock(hidden, inter, arch, bias=bias) for _ in range(n_layers)]
        )
        final_norm = nn.LayerNorm(hidden)

        if gpt2_style:
            self.transformer = nn.Module()
            self.transformer.h = blocks
            self.transformer.ln_f = final_norm
        elif nested_vlm:
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = blocks
            self.model.language_model.norm = final_norm
        else:
            self.model = nn.Module()
            self.model.layers = blocks
            self.model.norm = final_norm

        self._blocks = blocks
        self._norm = final_norm
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    @property
    def dtype(self):
        return self.lm_head.weight.dtype

    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        output_hidden_states=False,
        return_dict=True,
    ):
        h = self.embed(input_ids)
        hidden_states = [h] if output_hidden_states else None
        for blk in self._blocks:
            h = blk(h)
            if output_hidden_states:
                hidden_states.append(h)
        h = self._norm(h)
        if output_hidden_states:
            hidden_states[-1] = h
        logits = self.lm_head(h)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(
            loss=loss,
            logits=logits,
            hidden_states=tuple(hidden_states) if output_hidden_states else None,
        )


def _make_dataloader(n_batches: int = 4, batch_size: int = 2, seq_len: int = 12, vocab: int = 64):
    torch.manual_seed(123)
    batches = []
    for _ in range(n_batches):
        ids = torch.randint(1, vocab, (batch_size, seq_len))
        mask = torch.ones_like(ids)
        mask[:, -3:] = 0  # include padded tail to verify pad masking
        ids[:, -3:] = 0
        labels = ids.clone()
        labels[mask == 0] = -100
        batches.append({"input_ids": ids, "attention_mask": mask, "labels": labels})
    return DataLoader(batches, batch_size=None)


# -----------------------------------------------------------------------------
# Phase 1 tests: architecture resolution, bias preservation, and bug regressions
# -----------------------------------------------------------------------------


class TestPhase1ArchitectureAndFixes(unittest.TestCase):
    def test_auto_discovery_all_topologies_no_recursion(self):
        for name, kwargs, expected_arch in (
            ("llama", dict(arch=MLPArchitecture.GATED_SEPARATE), MLPArchitecture.GATED_SEPARATE),
            ("vlm_nested", dict(arch=MLPArchitecture.GATED_SEPARATE, nested_vlm=True), MLPArchitecture.GATED_SEPARATE),
            ("fused_bias", dict(arch=MLPArchitecture.GATED_FUSED, bias=True), MLPArchitecture.GATED_FUSED),
            ("gpt2_2layer", dict(arch=MLPArchitecture.STANDARD_2LAYER, gpt2_style=True, bias=True), MLPArchitecture.STANDARD_2LAYER),
        ):
            with self.subTest(name=name):
                model = _TinyLM(**kwargs)
                loc = find_decoder(model)
                self.assertIsNotNone(loc.mlp_spec)
                self.assertEqual(loc.mlp_spec.architecture, expected_arch)
                self.assertEqual(len(loc.layers), 3)

                resolver = ModuleSpecResolver(loc.mlp_spec)
                resolved = resolver.resolve_mlp(loc.layers[0])
                self.assertEqual(resolved.intermediate_size, 48)
                self.assertEqual(resolved.hidden_size, 16)
                # Ensure self_attn was never misclassified as MLP container.
                self.assertNotIn("attn", (resolved.container_attr or "").lower())

    def test_pruning_fused_and_2layer_preserves_biases_and_forward(self):
        for arch in (MLPArchitecture.GATED_SEPARATE, MLPArchitecture.GATED_FUSED, MLPArchitecture.STANDARD_2LAYER):
            with self.subTest(arch=arch):
                model = _TinyLM(arch=arch, bias=True)
                loc = find_decoder(model)
                resolver = ModuleSpecResolver(loc.mlp_spec)
                x = torch.randint(0, 64, (2, 8))

                for layer in loc.layers:
                    rmlp = resolver.resolve_mlp(layer)
                    imp = get_scorer("magnitude_l2").fn(mlp=rmlp)
                    res = prune_mlp(rmlp, prune_percent=0.25, precomputed_importance=imp, device="cpu")
                    rmlp.replace_projections(
                        new_down=res.new_down_proj,
                        new_gate=res.new_gate_proj,
                        new_up=res.new_up_proj,
                        new_gate_up=res.new_gate_up_proj,
                    )
                    self.assertEqual(res.new_size, 36)
                    self.assertIsNotNone(rmlp.down_proj.bias)

                out = model(x)
                self.assertEqual(out.logits.shape, (2, 8, 64))
                self.assertTrue(torch.isfinite(out.logits).all())

    def test_config_accepts_all_new_methods(self):
        with tempfile.TemporaryDirectory() as tmp:
            for method in ("sft_delta", "sft_delta_magnitude", "sft_movement"):
                cfg = PruneConfig(
                    prune_method=method,
                    base_model_path="base/model",
                    output=tmp,
                )
                self.assertEqual(cfg.prune_method, method)

            for method in ("swiglu_output", "obs", "taylor_act"):
                cfg = PruneConfig(
                    prune_method=method,
                    calibration_dataset="dummy/ds",
                    output=tmp,
                )
                self.assertEqual(cfg.prune_method, method)

    def test_weights_override_honored_and_padding_excluded(self):
        torch.manual_seed(0)
        model = _TinyLM()
        rmlp = ModuleSpecResolver().resolve_mlp(find_decoder(model).layers[0])
        s_gate_heavy = get_scorer("magnitude_l2").fn(mlp=rmlp, weights_override=[10.0, 0.0, 0.0])
        s_down_heavy = get_scorer("magnitude_l2").fn(mlp=rmlp, weights_override=[0.0, 0.0, 10.0])
        self.assertFalse(torch.allclose(s_gate_heavy, s_down_heavy))

        # Verify padded tokens (mask=0) are excluded from calibration n_tokens.
        loader = _make_dataloader(n_batches=2, batch_size=2, seq_len=12)
        stats = run_calibration(model, loader, device="cpu", collect_gram=True, show_progress=False)
        # 2 batches * 2 seqs * (12 - 3 valid tokens) = 36 valid tokens.
        self.assertEqual(stats.get(0, "down_proj").n_tokens, 36)


# -----------------------------------------------------------------------------
# Phase 2 tests: SFT movement, OBS, taylor_act, Ridge, sequential calibration
# -----------------------------------------------------------------------------


class TestPhase2AdvancedPruning(unittest.TestCase):
    def test_sft_movement_removes_weight_decay_and_distinguishes_sign(self):
        # Construct base vs final where:
        #   neuron 0: untouched except uniform 0.99 AdamW weight decay
        #   neuron 1: actively suppressed toward zero (0.5 * base)
        #   neuron 2: actively recruited / amplified (1.8 * base)
        hidden, inter = 8, 16
        base_mlp = _GatedSeparateMLP(hidden, inter)
        final_mlp = copy.deepcopy(base_mlp)
        with torch.no_grad():
            for p_f, p_b in zip(final_mlp.parameters(), base_mlp.parameters()):
                p_f.copy_(0.99 * p_b)
            # Suppress neuron 1 toward zero:
            final_mlp.gate_proj.weight[1] *= 0.4
            final_mlp.up_proj.weight[1] *= 0.4
            final_mlp.down_proj.weight[:, 1] *= 0.4
            # Recruit neuron 2 away from zero:
            final_mlp.gate_proj.weight[2] *= 2.0
            final_mlp.up_proj.weight[2] *= 2.0
            final_mlp.down_proj.weight[:, 2] *= 2.0

        rmlp = ModuleSpecResolver().resolve_mlp(final_mlp)
        scores = get_scorer("sft_movement").fn(
            mlp=rmlp,
            base_gate=base_mlp.gate_proj.weight.data.cpu(),
            base_up=base_mlp.up_proj.weight.data.cpu(),
            base_down=base_mlp.down_proj.weight.data.cpu(),
        )
        # Recruited neuron 2 must outrank both suppressed neuron 1 and decayed neuron 0!
        self.assertGreater(scores[2].item(), scores[1].item() * 2.0)
        self.assertGreater(scores[2].item(), scores[0].item() * 2.0)

    def test_cuda_model_with_cpu_base_weights_no_device_error(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        base_mlp = _GatedSeparateMLP(8, 16)
        final_mlp = copy.deepcopy(base_mlp).cuda()
        with torch.no_grad():
            final_mlp.down_proj.weight[:, 0] += 0.5
        rmlp = ModuleSpecResolver().resolve_mlp(final_mlp)
        for name in ("sft_delta", "sft_delta_magnitude", "sft_movement"):
            scores = get_scorer(name).fn(
                mlp=rmlp,
                base_gate=base_mlp.gate_proj.weight.data.cpu(),
                base_up=base_mlp.up_proj.weight.data.cpu(),
                base_down=base_mlp.down_proj.weight.data.cpu(),
            )
            self.assertEqual(scores.device.type, "cuda")
            self.assertTrue(torch.isfinite(scores).all())

    def test_obs_penalizes_collinear_neurons_and_ridge_recovers_output(self):
        torch.manual_seed(42)
        Z = torch.randn(512, 16)
        # Make neuron 15 an exact clone of neuron 0 (redundant!).
        Z[:, 15] = Z[:, 0] + 1e-3 * torch.randn(512)
        W = torch.ones(8, 16)
        G = Z.t() @ Z

        obs_scores = compute_obs_importance(W, G, damping=1e-4)
        # Redundant pair (0, 15) should score much lower than unique neurons (1..14).
        unique_min = obs_scores[1:15].min().item()
        self.assertLess(obs_scores[15].item(), unique_min * 0.2)

        keep = torch.arange(15)
        rem = torch.tensor([15])
        W_ridge = reconstruct_down_proj_ridge(W, G, keep, rem, damping=1e-4)
        err_naive = (Z @ W.t() - Z[:, keep] @ W[:, keep].t()).pow(2).mean().item()
        err_ridge = (Z @ W.t() - Z[:, keep] @ W_ridge.t()).pow(2).mean().item()
        self.assertLess(err_ridge, err_naive * 1e-3)

    def test_taylor_act_1d_and_restores_requires_grad(self):
        model = _TinyLM()
        orig_flags = {id(p): p.requires_grad for p in model.parameters()}
        loader = _make_dataloader(n_batches=2)
        stats = run_calibration(
            model, loader, device="cpu", collect_act_grads=True, show_progress=False
        )
        for p in model.parameters():
            self.assertEqual(p.requires_grad, orig_flags[id(p)])
        ag = stats.get(0, "down_proj").act_grad_abs_sum
        self.assertIsNotNone(ag)
        self.assertEqual(ag.shape, (48,))
        self.assertGreater(ag.sum().item(), 0.0)

    def test_sequential_sft_obs_with_ridge_end_to_end(self):
        torch.manual_seed(7)
        base_model = _TinyLM(inter=48, n_layers=3)
        final_model = copy.deepcopy(base_model)
        with torch.no_grad():
            for blk in final_model.model.layers:
                blk.mlp.down_proj.weight[:, :12] += 0.25

        loader = _make_dataloader(n_batches=3)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PruneConfig(
                model_name="final/model",
                base_model_path="base/model",
                prune_method=PruneMethod.SFT_OBS,
                prune_percent=0.25,
                device="cpu",
                dtype="float32",
                output=tmp,
                calibration_dataset="dummy",
                use_ridge_reconstruction=True,
                sequential_calibration=True,
            )
            with patch("src.func.update.load_model", return_value=(base_model, None)):
                pruned = update_model(final_model, cfg, calibration_dataloader=loader)

        self.assertEqual(pruned.config.intermediate_size, 36)
        self.assertEqual(pruned.model.layers[0].mlp.down_proj.in_features, 36)


# -----------------------------------------------------------------------------
# Phase 3 tests: Multi-sample CorpusEvaluator and Minitron KD recovery
# -----------------------------------------------------------------------------


class TestPhase3EvalAndDistillation(unittest.TestCase):
    def test_corpus_evaluator_zero_kl_on_identical_and_ridge_beats_naive(self):
        torch.manual_seed(9)
        model = _TinyLM(inter=48, n_layers=2)
        loader = _make_dataloader(n_batches=4)

        ev_id = CorpusEvaluator(loader, device="cpu", top_k=64)
        ev_id.cache_original(model)
        m_id = ev_id.evaluate_pruned(model)
        self.assertAlmostEqual(m_id.forward_kl, 0.0, places=5)
        self.assertAlmostEqual(m_id.top1_agreement, 1.0, places=5)
        self.assertAlmostEqual(m_id.hidden_cosine, 1.0, places=4)

        # Compare naive swiglu_output pruning vs OBS + Ridge on the same model.
        m_naive_model = copy.deepcopy(model)
        m_ridge_model = copy.deepcopy(model)
        with tempfile.TemporaryDirectory() as tmp:
            cfg_naive = PruneConfig(
                prune_method=PruneMethod.SWIGLU_OUTPUT,
                prune_percent=0.25,
                device="cpu",
                output=tmp,
                calibration_dataset="dummy",
                use_ridge_reconstruction=False,
            )
            cfg_ridge = PruneConfig(
                prune_method=PruneMethod.OBS,
                prune_percent=0.25,
                device="cpu",
                output=tmp,
                calibration_dataset="dummy",
                use_ridge_reconstruction=True,
                sequential_calibration=True,
            )
            update_model(m_naive_model, cfg_naive, calibration_dataloader=loader)
            update_model(m_ridge_model, cfg_ridge, calibration_dataloader=loader)

        m_naive = ev_id.evaluate_pruned(m_naive_model)
        m_ridge = ev_id.evaluate_pruned(m_ridge_model)
        self.assertLess(m_ridge.forward_kl, m_naive.forward_kl)

    def test_kd_recovery_reduces_kl_divergence(self):
        torch.manual_seed(11)
        model = _TinyLM(inter=48, n_layers=2)
        loader = _make_dataloader(n_batches=3)

        ev = CorpusEvaluator(loader, device="cpu", top_k=64)
        ev.cache_original(model)
        teacher_cache = cache_teacher_logits(model, loader, device="cpu", top_k=64, temperature=1.0)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = PruneConfig(
                prune_method=PruneMethod.MAGNITUDE_L2,
                prune_percent=0.35,
                device="cpu",
                output=tmp,
            )
            pruned = update_model(model, cfg)

        before = ev.evaluate_pruned(pruned)

        ft_cfg = PruneFTConfig(
            method=PruneFTMethod.KD_MLP_ONLY,
            train_epochs=8,
            train_learning_rate=5e-3,
            train_warmup_steps=1,
            kd_alpha=1.0,
            kd_temperature=1.0,
            kd_top_k=64,
        )
        recovered = train_kd(pruned, loader, teacher_cache, ft_cfg, device="cpu")
        after = ev.evaluate_pruned(recovered)
        self.assertLess(after.forward_kl, before.forward_kl)


if __name__ == "__main__":
    unittest.main(verbosity=2)
