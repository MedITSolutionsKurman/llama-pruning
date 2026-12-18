"""Unit & integration tests for hybrid depth + width pruning."""

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.config.prune_config import PruneConfig
from src.config.prune_method import PruneMethod
from src.func.update import update_model
from src.method.depth_prune import prune_decoder_layers, prune_depth


class _HybridAttn(nn.Module):
    def __init__(self, hidden: int, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        return self.proj(x)


class _HybridMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _HybridBlock(nn.Module):
    def __init__(self, hidden: int, inter: int, layer_idx: int, is_full: bool):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        if is_full:
            self.self_attn = _HybridAttn(hidden, layer_idx)
        else:
            self.linear_attn = _HybridAttn(hidden, layer_idx)
        self.mlp = _HybridMLP(hidden, inter)
        self._is_full = is_full

    def forward(self, x):
        attn = self.self_attn if self._is_full else self.linear_attn
        h = x + attn(self.input_layernorm(x))
        return h + self.mlp(h)


class _HybridTinyVLM(nn.Module):
    def __init__(self, vocab: int = 48, hidden: int = 16, inter: int = 48, n_layers: int = 6):
        super().__init__()
        layer_types = [
            "full_attention" if (i + 1) % 3 == 0 else "linear_attention"
            for i in range(n_layers)
        ]
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(
                num_hidden_layers=n_layers,
                intermediate_size=inter,
                layer_types=layer_types,
            ),
            torch_dtype=torch.float32,
        )
        self.embed = nn.Embedding(vocab, hidden)
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [_HybridBlock(hidden, inter, i, layer_types[i] == "full_attention") for i in range(n_layers)]
        )
        self.model.language_model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    @property
    def dtype(self):
        return self.lm_head.weight.dtype

    def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
        h = self.embed(input_ids)
        for blk in self.model.language_model.layers:
            h = blk(h)
        h = self.model.language_model.norm(h)
        return SimpleNamespace(logits=self.lm_head(h))


def _make_loader(n_batches: int = 4, batch_size: int = 2, seq_len: int = 10, vocab: int = 48):
    torch.manual_seed(0)
    batches = []
    for _ in range(n_batches):
        ids = torch.randint(1, vocab, (batch_size, seq_len))
        mask = torch.ones_like(ids)
        batches.append({"input_ids": ids, "attention_mask": mask})
    return DataLoader(batches, batch_size=None)


class TestHybridDepthAndWidthPruning(unittest.TestCase):
    def test_prune_decoder_layers_reindexes_and_slices_layer_types(self):
        model = _HybridTinyVLM(n_layers=6)
        # Drop layer 1 (linear) and layer 2 (full).
        kept = prune_decoder_layers(model, [1, 2])
        self.assertEqual(kept, [0, 3, 4, 5])
        tc = model.config.text_config
        self.assertEqual(tc.num_hidden_layers, 4)
        self.assertEqual(
            tc.layer_types,
            ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        )
        layers = model.model.language_model.layers
        self.assertEqual(len(layers), 4)
        for expected_idx, blk in enumerate(layers):
            holders = [sub.layer_idx for sub in blk.modules() if hasattr(sub, "layer_idx")]
            self.assertEqual(holders, [expected_idx])

    def test_greedy_loss_drops_near_identity_layer(self):
        torch.manual_seed(1)
        model = _HybridTinyVLM(n_layers=6)
        # Make layer 3 a near-identity pass-through so greedy_loss must select it first.
        with torch.no_grad():
            for p in model.model.language_model.layers[3].parameters():
                p.zero_()
        loader = _make_loader()
        dropped = prune_depth(
            model,
            loader,
            num_layers_to_prune=1,
            device="cpu",
            strategy="greedy_loss",
            protect_first=1,
            protect_last=1,
            shortlist_k=4,
            eval_batches=3,
        )
        self.assertEqual(dropped, [3])
        self.assertEqual(model.config.text_config.num_hidden_layers, 5)

    def test_hybrid_depth_plus_width_via_update_model(self):
        torch.manual_seed(2)
        model = _HybridTinyVLM(n_layers=6, inter=48)
        loader = _make_loader()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PruneConfig(
                prune_method=PruneMethod.SWIGLU_OUTPUT,
                prune_layers=2,
                depth_prune_strategy="greedy_loss",
                prune_percent=0.25,
                use_ridge_reconstruction=True,
                sequential_calibration=True,
                device="cpu",
                output=tmp,
                calibration_dataset="dummy",
            )
            pruned = update_model(model, cfg, calibration_dataloader=loader)

        tc = pruned.config.text_config
        self.assertEqual(tc.num_hidden_layers, 4)
        self.assertEqual(tc.intermediate_size, 36)
        self.assertEqual(len(tc.layer_types), 4)
        out = pruned(torch.randint(1, 48, (2, 8)))
        self.assertEqual(out.logits.shape, (2, 8, 48))
        self.assertTrue(torch.isfinite(out.logits).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
