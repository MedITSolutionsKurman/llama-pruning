"""Lossless safetensors checkpoint slicing for quantized and unquantized MoE models.

Slices expert and router tensors directly in safetensors files along dim 0 without
dequantizing or requantizing packed formats (NVFP4 uint8, MXFP8 float8_e4m3fn,
FP8, BF16, FP16), preserving exact scale/amax alignment and updating ``config.json``,
``hf_quant_config.json``, and ``model.safetensors.index.json``.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
from typing import Dict, List, Optional, Tuple

from safetensors import safe_open
from safetensors.torch import save_file
import torch


_LAYER_EXPERT_OR_ROUTER_RE = re.compile(
    r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\."
    r"(?:mlp|block_sparse_moe|feed_forward|ffn|moe)\."
    r"(?:experts|gate|router)(?:\.|$)"
)
_VISION_PREFIXES = ("model.visual.", "visual.", "vision_tower.", "vision_model.")
_EXPERT_COUNT_JSON_KEYS = (
    "n_routed_experts",
    "num_local_experts",
    "num_experts",
    "moe_num_experts",
)


@dataclass
class MoESliceReport:
    src_dir: str
    dst_dir: str
    orig_num_experts: int
    kept_num_experts: int
    tensors_total: int
    tensors_sliced: int
    tensors_dropped: int
    orig_bytes: int
    new_bytes: int

    @property
    def saved_bytes(self) -> int:
        return self.orig_bytes - self.new_bytes

    @property
    def compression_ratio(self) -> float:
        return (self.new_bytes / self.orig_bytes) if self.orig_bytes > 0 else 1.0


def _is_vision_key(key: str) -> bool:
    return any(key.startswith(p) for p in _VISION_PREFIXES)


def _match_layer_idx(key: str) -> Optional[int]:
    m = _LAYER_EXPERT_OR_ROUTER_RE.search(key)
    if m is None:
        return None
    return int(m.group(1))


def _update_config_json(
    cfg: dict,
    kept_experts: int,
    strip_vision: bool = False,
) -> dict:
    updated = json.loads(json.dumps(cfg))
    targets = [updated]
    if isinstance(updated.get("text_config"), dict):
        targets.append(updated["text_config"])

    for t in targets:
        for k in _EXPERT_COUNT_JSON_KEYS:
            if k in t:
                t[k] = kept_experts

    if strip_vision:
        updated.pop("vision_config", None)
    return updated


def _update_hf_quant_config(qcfg: dict, dropped_keys: set) -> dict:
    """Remove dropped tensor names (e.g. stripped vision tensors) from hf_quant_config."""
    updated = json.loads(json.dumps(qcfg))
    if not dropped_keys:
        return updated

    def _clean(obj):
        if isinstance(obj, dict):
            for k, v in list(obj.items()):
                if k == "tensors" and isinstance(v, list):
                    obj[k] = [t for t in v if t not in dropped_keys]
                else:
                    _clean(v)
        elif isinstance(obj, list):
            for item in obj:
                _clean(item)

    _clean(updated)
    return updated


def _collect_shard_files(src: Path) -> Tuple[List[Path], Optional[dict]]:
    index_path = src / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(index_data["weight_map"].values()))
        return [src / name for name in shard_names], index_data

    single = src / "model.safetensors"
    if single.exists():
        return [single], None

    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {src}")
    return shards, None


def slice_moe_safetensors_checkpoint(
    src_dir: str,
    dst_dir: str,
    keep_indices: Dict[int, torch.Tensor],
    orig_num_experts: int,
    strip_vision: bool = False,
    strip_vision_config: bool = False,
) -> MoESliceReport:
    """Slice a safetensors MoE checkpoint directly along the expert dimension.

    Parameters
    ----------
    src_dir:
        Source HF checkpoint directory containing ``config.json`` and ``*.safetensors``.
    dst_dir:
        Destination directory to write the sliced checkpoint.
    keep_indices:
        Mapping ``layer_idx -> 1D LongTensor`` of sorted expert indices to keep.
    orig_num_experts:
        Original expert count along dim 0 (e.g., 128 for Inkling-2-Mini).
    strip_vision:
        If True, omit ``model.visual.*`` / ``visual.*`` tensors from output safetensors
        and prune them from ``hf_quant_config.json`` (text-only serving).
    strip_vision_config:
        If True alongside ``strip_vision``, also drop ``vision_config`` from ``config.json``.
        Leave False when serving with vLLM ``--language-model-only`` on VLM architectures
        that still validate ``vision_config`` at config parse time.
    """
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    kept_lengths = {int(v.numel()) for v in keep_indices.values()}
    if len(kept_lengths) != 1:
        raise ValueError(
            f"All MoE layers must keep the same expert count for HF/vLLM config; got {kept_lengths}."
        )
    kept_experts = next(iter(kept_lengths))

    # Copy non-weight metadata files and subdirectories (e.g. tiktoken/).
    skip_files = {"config.json", "hf_quant_config.json", "model.safetensors.index.json"}
    for entry in src.iterdir():
        if entry.name.startswith(".") or entry.suffix == ".safetensors" or entry.name in skip_files:
            continue
        target = dst / entry.name
        if entry.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(entry, target)
        else:
            shutil.copy2(entry, target)

    shard_files, orig_index = _collect_shard_files(src)

    keep_cpu = {
        layer_idx: idx.detach().to(device="cpu", dtype=torch.long)
        for layer_idx, idx in keep_indices.items()
    }

    tensors_total = 0
    tensors_sliced = 0
    tensors_dropped = 0
    orig_bytes = 0
    new_bytes = 0
    dropped_keys = set()
    new_weight_map: Dict[str, str] = {}

    for shard_path in shard_files:
        out_tensors: Dict[str, torch.Tensor] = {}
        shard_metadata: Optional[Dict[str, str]] = None

        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            shard_metadata = f.metadata()
            for key in f.keys():
                tensors_total += 1
                tensor = f.get_tensor(key)
                t_bytes = tensor.numel() * tensor.element_size()
                orig_bytes += t_bytes

                if strip_vision and _is_vision_key(key):
                    tensors_dropped += 1
                    dropped_keys.add(key)
                    continue

                layer_idx = _match_layer_idx(key)
                if (
                    layer_idx is not None
                    and layer_idx in keep_cpu
                    and tensor.ndim >= 1
                    and tensor.shape[0] == orig_num_experts
                ):
                    idx = keep_cpu[layer_idx]
                    tensor = tensor.index_select(0, idx).contiguous()
                    tensors_sliced += 1

                new_bytes += tensor.numel() * tensor.element_size()
                out_tensors[key] = tensor
                new_weight_map[key] = shard_path.name

        save_file(out_tensors, str(dst / shard_path.name), metadata=shard_metadata)
        del out_tensors

    # Write updated config.json.
    cfg_path = src / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        updated_cfg = _update_config_json(
            cfg,
            kept_experts=kept_experts,
            strip_vision=(strip_vision and strip_vision_config),
        )
        (dst / "config.json").write_text(
            json.dumps(updated_cfg, indent=2) + "\n", encoding="utf-8"
        )

    # Write updated hf_quant_config.json if present.
    qcfg_path = src / "hf_quant_config.json"
    if qcfg_path.exists():
        qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
        updated_qcfg = _update_hf_quant_config(qcfg, dropped_keys)
        (dst / "hf_quant_config.json").write_text(
            json.dumps(updated_qcfg, indent=2) + "\n", encoding="utf-8"
        )

    # Write updated model.safetensors.index.json if source was indexed.
    if orig_index is not None:
        new_index = {
            "metadata": {"total_size": new_bytes},
            "weight_map": new_weight_map,
        }
        (dst / "model.safetensors.index.json").write_text(
            json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
        )

    return MoESliceReport(
        src_dir=str(src),
        dst_dir=str(dst),
        orig_num_experts=orig_num_experts,
        kept_num_experts=kept_experts,
        tensors_total=tensors_total,
        tensors_sliced=tensors_sliced,
        tensors_dropped=tensors_dropped,
        orig_bytes=orig_bytes,
        new_bytes=new_bytes,
    )
