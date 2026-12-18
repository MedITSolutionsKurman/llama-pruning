from copy import deepcopy
from logging import getLogger
from typing import List, Optional

import torch
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizer

from config.prune_config import PruneConfig
from config.prune_method import (
    METHODS_NEED_BASE_MODEL,
    METHODS_NEED_CALIBRATION,
    METHODS_NEED_GRADIENTS,
    METHODS_VIA_SCORERS,
    PruneMethod,
)
from src.calibration.runner import run_calibration
from src.calibration.stats import CalibrationStats
from src.func.energy.analyze import analyze_layer_energy
from src.method.mk_prune import prune_mlp
from src.method.scorers import get_scorer
from src.model.activation_hook import ActivationGradientHooks
from src.model.ft import train
from src.model.load import load_model
from src.model.locate import (
    find_decoder,
    find_input_layernorm,
    update_config_intermediate_size,
)
from src.model.module_spec import ModuleSpecResolver
from src.model.quantization import check_model_quantization

logger = getLogger()


def _extract_base_mlp_weights(
    base_model_path: str,
    expected_num_layers: int,
    dtype: torch.dtype,
    cache_dir: Optional[str],
) -> tuple[List[Optional[torch.Tensor]], List[torch.Tensor], List[torch.Tensor]]:
    """Load the base model onto CPU, extract per-layer MLP weights, and release it."""
    logger.info(
        f"Loading base model from {base_model_path} on CPU for delta computation..."
    )
    base_model, _ = load_model(
        base_model_path,
        device="cpu",
        dtype=dtype,
        cache_dir=cache_dir,
    )
    base_decoder = find_decoder(base_model)
    base_layers = base_decoder.layers
    if len(base_layers) != expected_num_layers:
        raise ValueError(
            f"Base model has {len(base_layers)} decoder layers but "
            f"final model has {expected_num_layers}. They must match."
        )

    base_resolver = (
        ModuleSpecResolver(base_decoder.mlp_spec)
        if base_decoder.mlp_spec
        else ModuleSpecResolver()
    )
    base_gate_weights: List[Optional[torch.Tensor]] = []
    base_up_weights: List[torch.Tensor] = []
    base_down_weights: List[torch.Tensor] = []

    for base_layer in base_layers:
        resolved_base = base_resolver.resolve_mlp(base_layer)
        gw = resolved_base.get_gate_weight()
        base_gate_weights.append(gw.detach().cpu().clone() if gw is not None else None)
        base_up_weights.append(resolved_base.get_up_weight().detach().cpu().clone())
        base_down_weights.append(resolved_base.get_down_weight().detach().cpu().clone())

    del base_layers
    del base_decoder
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Base model weights extracted to CPU; base model released.")
    return base_gate_weights, base_up_weights, base_down_weights


def update_model(
    model: nn.Module,
    config: PruneConfig,
    tokenizer: Optional[PreTrainedTokenizer] = None,
    deepcopy_model: bool = False,
) -> nn.Module:
    """Prune MLP neurons across all resolved decoder layers of ``model``."""
    if deepcopy_model:
        model = deepcopy(model)

    quant_info = check_model_quantization(model)
    if quant_info["is_quantized"]:
        logger.info(
            f"Model is quantized. Pruning will be done using {model.config.torch_dtype}."
        )
        model = load_model(
            config.model_name,
            device=config.device,
            dtype=model.config.torch_dtype,
            cache_dir=config.cache_dir,
        )[0]

    # Locate the decoder stack first so base-model validation and calibration
    # share the same discovered MLP specification.
    decoder = find_decoder(model)
    decoder_layers = decoder.layers
    decoder_norm = decoder.norm
    mlp_spec = decoder.mlp_spec
    resolver = ModuleSpecResolver(mlp_spec) if mlp_spec else ModuleSpecResolver()

    logger.info(
        f"Decoder located at '{decoder.path}' with {len(decoder_layers)} layers "
        f"(architecture={mlp_spec.architecture.value if mlp_spec and mlp_spec.architecture else 'auto'})"
    )

    # Pre-extract base model weights on CPU when a delta method is selected.
    base_gate_weights: List[Optional[torch.Tensor]] = []
    base_up_weights: List[torch.Tensor] = []
    base_down_weights: List[torch.Tensor] = []
    if config.prune_method in METHODS_NEED_BASE_MODEL:
        if not config.base_model_path:
            raise ValueError(
                f"Pruning method '{config.prune_method}' requires config.base_model_path."
            )
        base_gate_weights, base_up_weights, base_down_weights = _extract_base_mlp_weights(
            base_model_path=config.base_model_path,
            expected_num_layers=len(decoder_layers),
            dtype=getattr(torch, config.dtype),
            cache_dir=config.cache_dir,
        )

    logger.info(
        f"Pruning model, using {config.prune_method} method, "
        f"normalizing weights: {config.use_normalized_weights}, "
        f"layer norm tweaks: {config.use_layer_norm_tweaks}, "
        f"layer norm scale: {config.layer_norm_scale}, "
        f"target size: {config.target_size}, "
        f"gate_up_down_weight_weights: {config.gate_up_down_weight_weights}"
    )

    tokens = None
    if config.training is not None and (
        config.training.train_epochs > 0
        or config.prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS
    ):
        logger.info("Tokenizing training dataset...")
        if not config.apply_chat_template:
            tokens = config.training.train_dataset.map(
                lambda x: tokenizer(
                    x["text"],
                    return_tensors="pt",
                    max_length=config.training.train_max_length,
                    truncation=True,
                    padding="max_length",
                ),
                remove_columns=[
                    x
                    for x in config.training.train_dataset.column_names
                    if x != "conversations"
                ],
            )
        else:
            if "messages" in config.training.train_dataset.column_names:
                config.training.train_dataset = config.training.train_dataset.rename_column(
                    "messages", "conversations"
                )
            tokens = config.training.train_dataset.map(
                lambda x: tokenizer.apply_chat_template(
                    x["conversations"],
                    tokenize=True,
                    add_generation_prompt=False,
                    return_tensors="pt",
                    max_length=config.training.train_max_length,
                    truncation=True,
                    return_dict=True,
                    padding="max_length",
                ),
                remove_columns=[
                    x
                    for x in config.training.train_dataset.column_names
                    if x != "conversations"
                ],
            )

        tokens = tokens.with_format("torch")
        tokens = DataLoader(
            tokens.select_columns(["input_ids", "attention_mask"]),
            batch_size=config.training.train_batch_size,
            shuffle=False,
            collate_fn=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        )

    # Calibration pass for data-aware scorers.
    calibration_stats: Optional[CalibrationStats] = None
    if config.prune_method in METHODS_NEED_CALIBRATION:
        if tokenizer is None:
            raise ValueError(
                f"Tokenizer is required for calibration method '{config.prune_method}'."
            )
        calib_loader = _build_calibration_dataloader(config, tokenizer)
        calibration_stats = run_calibration(
            model=model,
            dataloader=calib_loader,
            device=config.device,
            collect_grads=(config.prune_method in METHODS_NEED_GRADIENTS),
            autocast_dtype=model.dtype if config.device == "cuda" else None,
        )

    hooks = None
    if config.prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS:
        if tokenizer is None:
            raise ValueError("Tokenizer is required for this method.")
        if config.training is None or config.training.train_dataset is None:
            raise ValueError("Training dataset is required for this method.")
        if "conversations" not in config.training.train_dataset.column_names:
            raise ValueError("Training dataset must have 'conversations' column.")

        hooks = ActivationGradientHooks(resolver=resolver)
        hooks.register_hooks(model)
        logger.info("Calculating activations and gradients...")

        for batch in tqdm(tokens):
            input_ids = batch["input_ids"].squeeze(1).to(config.device)
            attention_mask = batch["attention_mask"].squeeze(1).to(config.device)
            if config.device == "cuda":
                with torch.amp.autocast(device_type=config.device, dtype=model.dtype):
                    outputs = model(
                        input_ids,
                        attention_mask=attention_mask,
                        labels=input_ids,
                        return_dict=True,
                    )
                    loss = outputs.loss
            else:
                outputs = model(
                    input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids,
                    return_dict=True,
                )
                loss = outputs.loss
            loss.backward()
            model.zero_grad()
            if config.device == "cuda":
                torch.cuda.empty_cache()

    new_intermediate_size: Optional[int] = None
    last_layer_original_sum: Optional[torch.Tensor] = None
    last_layer_pruned_sum: Optional[torch.Tensor] = None
    pre_energy_by_layer = []

    for idx, layer in tqdm(enumerate(decoder_layers), total=len(decoder_layers)):
        resolved_mlp = resolver.resolve_mlp(layer)
        energy_info = analyze_layer_energy(resolved_mlp)
        pre_energy_by_layer.append(energy_info)

        activations = None
        gradients = None
        if config.prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS:
            assert hooks is not None
            activations, gradients = hooks.get_layer_statistics(f"layer_{idx}")

        precomputed_importance = None
        if config.prune_method in METHODS_VIA_SCORERS:
            spec = get_scorer(config.prune_method)
            if spec is None:
                raise ValueError(
                    f"No registered scorer for method '{config.prune_method}'."
                )
            layer_stats = (
                calibration_stats.layers.get(idx)
                if calibration_stats is not None
                else None
            )
            base_gate = base_gate_weights[idx] if base_gate_weights else None
            base_up = base_up_weights[idx] if base_up_weights else None
            base_down = base_down_weights[idx] if base_down_weights else None
            precomputed_importance = spec.fn(
                mlp=resolved_mlp,
                parameters=config.parameters,
                weights_override=config.gate_up_down_weight_weights,
                stats=layer_stats,
                base_gate=base_gate,
                base_up=base_up,
                base_down=base_down,
            )

        scale_batches = (
            len(config.training.train_dataset) / config.training.train_batch_size
            if config.prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS
            else 1.0
        )
        pruned = prune_mlp(
            resolved_mlp,
            config.prune_percent,
            prune_method=config.prune_method,
            use_normalized_weights=config.use_normalized_weights,
            device=config.device,
            target_size=config.target_size,
            use_full_precision=config.use_full_precision,
            gate_up_down_t_weight_weights=config.gate_up_down_weight_weights,
            activations=(
                [a / scale_batches for a in activations]
                if activations is not None
                else None
            ),
            gradients=(
                [g / scale_batches for g in gradients]
                if gradients is not None
                else None
            ),
            parameters=config.parameters,
            precomputed_importance=precomputed_importance,
        )

        if config.use_layer_norm_tweaks:
            orig_sum = sum(
                torch.abs(mod.weight.data).sum()
                for _, mod in resolved_mlp.linear_modules()
            )
            pruned_mods = [
                m
                for m in (
                    pruned.new_gate_proj,
                    pruned.new_up_proj,
                    pruned.new_gate_up_proj,
                    pruned.new_down_proj,
                )
                if m is not None
            ]
            pruned_sum = sum(torch.abs(m.weight.data).sum() for m in pruned_mods)
            last_layer_original_sum = orig_sum
            last_layer_pruned_sum = pruned_sum

            if idx < len(decoder_layers) - 1:
                next_norm = find_input_layernorm(decoder_layers[idx + 1])
                if next_norm is not None:
                    next_norm.weight.data *= (
                        1.0
                        + (1.0 - torch.abs(pruned_sum / orig_sum))
                        / config.layer_norm_scale
                    )

        resolved_mlp.replace_projections(
            new_down=pruned.new_down_proj,
            new_gate=pruned.new_gate_proj,
            new_up=pruned.new_up_proj,
            new_gate_up=pruned.new_gate_up_proj,
        )

        pruned_energy_info = analyze_layer_energy(resolved_mlp)
        if config.device == "cuda":
            torch.cuda.empty_cache()

        for key in energy_info.keys():
            logger.info(
                f"Layer {idx} energy {key}: {energy_info[key].item()}, "
                f"pruned energy {key}: {pruned_energy_info[key].item()}, "
                f"diff: {energy_info[key].item() - pruned_energy_info[key].item()}"
            )

        if new_intermediate_size is None:
            new_intermediate_size = pruned.new_size

    if (
        config.use_layer_norm_tweaks
        and decoder_norm is not None
        and last_layer_original_sum is not None
        and last_layer_pruned_sum is not None
    ):
        decoder_norm.weight.data *= (
            1.0
            + (1.0 - torch.abs(last_layer_pruned_sum / last_layer_original_sum))
            / config.layer_norm_scale
        )

    if hooks is not None:
        hooks.remove_hooks()
        if config.device == "cuda":
            torch.cuda.empty_cache()

    if new_intermediate_size is not None:
        update_config_intermediate_size(model, new_intermediate_size)

    if config.training is not None and config.training.train_epochs > 0 and tokens is not None:
        generation_prompt = None
        if config.apply_chat_template:
            tmp_prompt = [{"role": "user", "content": "prompt"}]
            prompt_without = tokenizer.apply_chat_template(
                tmp_prompt, add_generation_prompt=False, tokenize=True
            )
            prompt_with = tokenizer.apply_chat_template(
                tmp_prompt, add_generation_prompt=True, tokenize=True
            )
            generation_prompt = prompt_with[len(prompt_without) :]

        model = train(
            model,
            tokens,
            config.training,
            device=config.device,
            generation_prompt=generation_prompt,
        )

        for layer_idx, layer in enumerate(decoder_layers):
            resolved_layer = resolver.resolve_mlp(layer)
            pruned_ft_energy_info = analyze_layer_energy(resolved_layer)
            orig_e = pre_energy_by_layer[layer_idx]
            for key in orig_e.keys():
                logger.info(
                    f"Layer {layer_idx} energy {key}: {orig_e[key].item()}, "
                    f"pruned fine-tuned energy {key}: {pruned_ft_energy_info[key].item()}, "
                    f"diff: {orig_e[key].item() - pruned_ft_energy_info[key].item()}"
                )

    return model


def _build_calibration_dataloader(
    config: PruneConfig, tokenizer: PreTrainedTokenizer
) -> DataLoader:
    """Builds a tokenized DataLoader for the calibration pass."""
    src_dataset = None
    max_length = config.calibration_max_length
    batch_size = config.calibration_batch_size
    n_samples = config.calibration_dataset_size

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if config.calibration_dataset is not None:
        if isinstance(config.calibration_dataset, str):
            src_dataset = load_dataset(
                config.calibration_dataset,
                split=f"train[:{n_samples}]",
                cache_dir=config.cache_dir,
            )
        else:
            src_dataset = config.calibration_dataset.select(
                range(min(n_samples, len(config.calibration_dataset)))
            )
    elif config.training is not None and config.training.train_dataset is not None:
        src_dataset = config.training.train_dataset
        max_length = config.training.train_max_length or max_length
        batch_size = config.training.train_batch_size or batch_size
    else:
        raise ValueError("No calibration or training dataset available.")

    if not config.apply_chat_template:
        if "text" not in src_dataset.column_names:
            raise ValueError(
                "Calibration dataset must have a 'text' column when apply_chat_template is False."
            )
        tokens = src_dataset.map(
            lambda x: tokenizer(
                x["text"],
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
                padding="max_length",
            ),
            remove_columns=[c for c in src_dataset.column_names if c != "conversations"],
        )
    else:
        if "messages" in src_dataset.column_names and "conversations" not in src_dataset.column_names:
            src_dataset = src_dataset.rename_column("messages", "conversations")
        if "conversation" in src_dataset.column_names and "conversations" not in src_dataset.column_names:
            src_dataset = src_dataset.rename_column("conversation", "conversations")
        if "conversations" not in src_dataset.column_names:
            raise ValueError(
                "Calibration dataset must have a 'conversations' (or 'messages') column when apply_chat_template is True."
            )
        tokens = src_dataset.map(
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
            remove_columns=[c for c in src_dataset.column_names if c != "conversations"],
        )

    tokens = tokens.with_format("torch")
    return DataLoader(
        tokens.select_columns(["input_ids", "attention_mask"]),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
