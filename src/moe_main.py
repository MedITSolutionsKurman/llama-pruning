"""CLI entrypoint for MoE expert pruning (REAP + lossless safetensors slicing).

Supports two workflows:
  1. ``calibrate``: run calibration samples through an MoE model (including looped
     transformers like Inkling-2-Mini) and save per-layer REAP/frequency stats.
  2. ``slice``: given saved stats (or live calibration), slice a safetensors MoE
     checkpoint losslessly along the expert dimension (NVFP4 / MXFP8 / FP8 / BF16)
     with optional vision-tower stripping.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

from datasets import load_dataset
from huggingface_hub import snapshot_download
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

from src.method.moe_locate import find_moe_layers
from src.method.moe_prune import (
    MoEExpertStats,
    collect_moe_expert_stats,
    prune_moe_model_inplace,
    select_experts_to_keep,
)
from src.method.moe_safetensors import slice_moe_safetensors_checkpoint


def _format_sample_text(row: dict, tokenizer) -> str:
    if "messages" in row and isinstance(row["messages"], list):
        try:
            return tokenizer.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=False
            )
        except Exception:
            parts = []
            for m in row["messages"]:
                if isinstance(m, dict):
                    parts.append(f"{m.get('role', '')}: {m.get('content', '')}")
            return "\n".join(parts)
    for col in ("text", "content", "prompt", "instruction"):
        if col in row and isinstance(row[col], str) and row[col].strip():
            return row[col]
    return ""


def build_calibration_batches(
    tokenizer,
    dataset_name: str,
    split: str,
    num_samples: int,
    max_length: int,
    seed: int = 42,
    extra_texts: List[str] = None,
) -> List[Dict[str, torch.Tensor]]:
    ds = load_dataset(dataset_name, split=split)
    ds = ds.shuffle(seed=seed)

    texts: List[str] = []
    if extra_texts:
        texts.extend(extra_texts)

    for row in ds:
        if len(texts) >= num_samples:
            break
        txt = _format_sample_text(row, tokenizer)
        if len(txt) >= 128:
            texts.append(txt)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    batches: List[Dict[str, torch.Tensor]] = []
    for txt in texts[:num_samples]:
        enc = tokenizer(
            txt,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_tensors="pt",
        )
        if enc["input_ids"].shape[1] >= 16:
            batches.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                }
            )
    return batches


def save_stats(stats_by_layer: Dict[int, MoEExpertStats], path: str) -> None:
    payload = {
        layer_idx: {
            "layer_idx": st.layer_idx,
            "num_experts": st.num_experts,
            "freq": st.freq,
            "router_mass": st.router_mass,
            "reap": st.reap,
            "reap_sq": st.reap_sq,
            "calls": st.calls,
            "tokens_seen": st.tokens_seen,
        }
        for layer_idx, st in sorted(stats_by_layer.items())
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_stats(path: str) -> Dict[int, MoEExpertStats]:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    return {int(k): MoEExpertStats(**v) for k, v in raw.items()}


def summarize_energy_curve(
    stats_by_layer: Dict[int, MoEExpertStats],
    metric: str = "reap",
    candidate_counts: List[int] = None,
) -> None:
    first = next(iter(stats_by_layer.values()))
    orig_e = first.num_experts
    if candidate_counts is None:
        candidate_counts = [
            c for c in (int(orig_e * 0.875), int(orig_e * 0.75), int(orig_e * 0.625), int(orig_e * 0.5), int(orig_e * 0.375))
            if 1 <= c < orig_e
        ]

    print(f"\n=== MoE Energy Retention Curve (metric={metric}, layers={len(stats_by_layer)}, orig_experts={orig_e}) ===")
    for k in candidate_counts:
        ratios = []
        dead_counts = []
        for st in stats_by_layer.values():
            s = st.score(metric)
            total = float(s.sum().item())
            kept = float(torch.topk(s, k=k, largest=True).values.sum().item())
            ratios.append((kept / total) if total > 0 else 1.0)
            dead_counts.append(int((st.freq == 0).sum().item()))
        mean_ret = 100.0 * sum(ratios) / len(ratios)
        min_ret = 100.0 * min(ratios)
        max_ret = 100.0 * max(ratios)
        print(
            f"  keep {k:3d}/{orig_e} (-{100.0*(1 - k/orig_e):4.1f}%): "
            f"mean={mean_ret:6.2f}%  min_layer={min_ret:6.2f}%  max_layer={max_ret:6.2f}%  "
            f"(avg dead experts={sum(dead_counts)/len(dead_counts):.1f})"
        )


def parse_args():
    p = argparse.ArgumentParser(description="MoE REAP Expert Pruning & Lossless Safetensors Slicing")
    p.add_argument("--model", type=str, required=True, help="HF model ID or local checkpoint directory")
    p.add_argument("--output_dir", type=str, default=None, help="Output directory for pruned checkpoint")
    p.add_argument("--stats_path", type=str, default="logs/moe_reap_stats.pt", help="Save/load path for REAP stats")
    p.add_argument("--load_stats", action="store_true", help="Skip calibration and load existing --stats_path")
    p.add_argument("--kept_experts", type=int, default=0, help="Target experts per layer (0 = calibrate & report only)")
    p.add_argument("--metric", type=str, default="reap", choices=["reap", "reap_l2", "reap_hybrid", "router_mass", "frequency"])
    p.add_argument("--dataset", type=str, default="angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k")
    p.add_argument("--split", type=str, default="train")
    p.add_argument("--num_samples", type=int, default=64)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_gpu_mem", type=str, default="19GiB", help="Max VRAM for accelerate device_map='auto'")
    p.add_argument("--max_cpu_mem", type=str, default="95GiB", help="Max CPU RAM for accelerate device_map='auto'")
    p.add_argument("--strip_vision", action="store_true", help="Drop model.visual.* tensors when slicing safetensors")
    p.add_argument("--strip_vision_config", action="store_true", help="Also remove vision_config from config.json")
    p.add_argument("--inplace_save", action="store_true", help="Save via HF model.save_pretrained instead of lossless safetensors slicing")
    return p.parse_args()


def main():
    args = parse_args()

    if args.load_stats:
        stats_by_layer = load_stats(args.stats_path)
        model = None
        moe_layers = None
    else:
        print(f"Loading tokenizer & model: {args.model}")
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        batches = build_calibration_batches(
            tokenizer=tokenizer,
            dataset_name=args.dataset,
            split=args.split,
            num_samples=args.num_samples,
            max_length=args.max_length,
            seed=args.seed,
        )
        print(f"Prepared {len(batches)} calibration sequences (max_length={args.max_length})")

        load_kwargs = {
            "dtype": torch.bfloat16,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        if torch.cuda.is_available():
            load_kwargs["device_map"] = "auto"
            load_kwargs["max_memory"] = {0: args.max_gpu_mem, "cpu": args.max_cpu_mem}

        cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
        if type(cfg) in AutoModelForCausalLM._model_mapping:
            model_cls = AutoModelForCausalLM
        elif type(cfg) in AutoModelForImageTextToText._model_mapping:
            model_cls = AutoModelForImageTextToText
        else:
            model_cls = AutoModelForCausalLM

        model = model_cls.from_pretrained(args.model, **load_kwargs)
        moe_layers = find_moe_layers(model)
        print(
            f"Discovered {len(moe_layers)} MoE layers "
            f"(kind={moe_layers[0].kind.value}, experts={moe_layers[0].num_experts}, top_k={moe_layers[0].top_k})"
        )

        stats_by_layer = collect_moe_expert_stats(model, batches, moe_layers, show_progress=True)
        save_stats(stats_by_layer, args.stats_path)
        print(f"Saved MoE calibration stats to {args.stats_path}")

    summarize_energy_curve(stats_by_layer, metric=args.metric)

    if args.kept_experts <= 0 or not args.output_dir:
        return

    first = next(iter(stats_by_layer.values()))
    top_k = moe_layers[0].top_k if moe_layers else 1
    keep_indices = select_experts_to_keep(
        stats_by_layer,
        kept_experts=args.kept_experts,
        metric=args.metric,
        top_k=top_k,
    )

    if args.inplace_save:
        if model is None:
            raise ValueError("--inplace_save cannot be combined with --load_stats")
        prune_moe_model_inplace(model, keep_indices, moe_layers)
        model.save_pretrained(args.output_dir)
        AutoTokenizer.from_pretrained(args.model, trust_remote_code=True).save_pretrained(args.output_dir)
        print(f"Saved pruned BF16 model to {args.output_dir}")
    else:
        src_dir = args.model if Path(args.model).is_dir() else snapshot_download(args.model, local_files_only=True)
        report = slice_moe_safetensors_checkpoint(
            src_dir=src_dir,
            dst_dir=args.output_dir,
            keep_indices=keep_indices,
            orig_num_experts=first.num_experts,
            strip_vision=args.strip_vision,
            strip_vision_config=args.strip_vision_config,
        )
        summary_path = Path(args.output_dir) / "moe_prune_summary.json"
        summary_path.write_text(
            json.dumps(
                {
                    "model": args.model,
                    "metric": args.metric,
                    "orig_num_experts": report.orig_num_experts,
                    "kept_num_experts": report.kept_num_experts,
                    "strip_vision": args.strip_vision,
                    "orig_gb": round(report.orig_bytes / 1e9, 3),
                    "new_gb": round(report.new_bytes / 1e9, 3),
                    "saved_gb": round(report.saved_bytes / 1e9, 3),
                    "tensors_sliced": report.tensors_sliced,
                    "tensors_dropped": report.tensors_dropped,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"Lossless slice complete -> {args.output_dir}: "
            f"{report.orig_bytes/1e9:.2f} GB -> {report.new_bytes/1e9:.2f} GB "
            f"(saved {report.saved_bytes/1e9:.2f} GB, sliced {report.tensors_sliced} tensors, "
            f"dropped {report.tensors_dropped} vision tensors)"
        )


if __name__ == "__main__":
    main()
