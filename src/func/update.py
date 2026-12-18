import torch
import torch.nn as nn
import bitsandbytes as bnb

from typing import Optional
from tqdm import tqdm
from logging import getLogger

from copy import deepcopy

from transformers import PreTrainedTokenizer, DataCollatorForLanguageModeling

from src.method.mk_prune import prune_neuron_pairs
from src.method.scorers import get_scorer
from src.model.activation_hook import ActivationGradientHooks
from src.model.locate import find_decoder
from src.model.module_spec import ModuleSpecResolver
from src.calibration.runner import run_calibration
from src.calibration.stats import CalibrationStats
from config.prune_method import (
    PruneMethod,
    METHODS_NEED_CALIBRATION,
    METHODS_NEED_GRADIENTS,
    METHODS_VIA_SCORERS,
    METHODS_NEED_BASE_MODEL,
)
from config.prune_config import PruneConfig
from datasets import Dataset, load_dataset
from torch.utils.data import DataLoader
from src.model.load import load_model
from src.model.quantization import check_model_quantization
from src.func.energy.align import align_weight_energies
from src.func.energy.analyze import analyze_layer_energy
from src.func.energy.rescale import rescale_weight
from src.model.ft import train

logger = getLogger()


# Iterates throught the model layers and applies pruning.
# Note: This method was previously copied from the source given below:
# https://github.com/peremartra/Large-Language-Model-Notebooks-Course/blob/main/6-PRUNING/6_3_pruning_structured_llama3.2-1b_OK.ipynb
# It was modified to include new ways to calculate the importance score, include the target_size parameter and take normalizations into account.
def update_model(
    model: nn.Module,
    config: PruneConfig,
    tokenizer: Optional[PreTrainedTokenizer] = None,
    deepcopy_model: bool = False,
) -> nn.Module:
    """
    It modifies each mlp layer present in model, to retain only the most
    important neurons. Creating new smaller versions of each layer pruned.

    Args:
    - model: Model to prune.
    - config: Prune configuration.
    - deepcopy_model: If True, the model will be copied before pruning. (default: False)

    Returns:
    - model: New pruned model.
    """
    new_intermediate_size = None
    tokens = None
    base_model = None
    base_decoder_layers = None

    # -- Load base model for sft_delta / sft_delta_magnitude scorers --
    if config.prune_method in METHODS_NEED_BASE_MODEL:
        if not config.base_model_path:
            raise ValueError(
                f"Pruning method '{config.prune_method}' requires config.base_model_path."
            )
        logger.info(
            f"Loading base model from {config.base_model_path} for delta computation..."
        )
        base_model, _ = load_model(
            config.base_model_path,
            device=config.device,
            dtype=getattr(torch, config.dtype),
            cache_dir=config.cache_dir,
        )
        base_decoder = find_decoder(base_model)
        base_decoder_layers = base_decoder.layers
        if len(base_decoder_layers) != len(decoder_layers):
            raise ValueError(
                f"Base model has {len(base_decoder_layers)} decoder layers but "
                f"final model has {len(decoder_layers)}. They must match."
            )

    # -- Pre-extract base weight tensors and release the base model immediately --
    # The base model is only needed for the sft_delta scorer, which reads
    # per-layer gate/up/down weights.  We copy those tensors to CPU and
    # delete the base model so it doesn't hold GPU memory for the entire
    # pruning loop.
    base_gate_weights: list[torch.Tensor] = []
    base_up_weights: list[torch.Tensor] = []
    base_down_weights: list[torch.Tensor] = []
    if base_decoder_layers is not None:
        for base_layer in base_decoder_layers:
            base_mlp = base_layer.mlp
            base_gate_weights.append(base_mlp.gate_proj.weight.data.cpu().clone())
            base_up_weights.append(base_mlp.up_proj.weight.data.cpu().clone())
            base_down_weights.append(base_mlp.down_proj.weight.data.cpu().clone())
        # Release the base model and its decoder.
        base_decoder_layers = None
        if base_model is not None:
            del base_model
            base_model = None
        torch.cuda.empty_cache()
        logger.info("Base model weights extracted to CPU; base model released.")

    logger.info(
        f"Pruning model, using {config.prune_method} method, "
        f"normalizing weights: {config.use_normalized_weights}, "
        f"layer norm tweaks: {config.use_layer_norm_tweaks}, "
        f"layer norm scale: {config.layer_norm_scale} "
        f"target size: {config.target_size}, "
        f"gate up weight weights: {config.gate_up_down_weight_weights}\n"
    )

    if config.training is not None and (config.training.train_epochs > 0 or config.prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS):

        logger.info("Tokenizing eval dataset...")

        # Tokenize eval dataset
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
                    x for x in config.training.train_dataset.column_names if x != "conversations"
                ],
            )
        else:
            if 'messages' in config.training.train_dataset.column_names:
                config.training.train_dataset = config.training.train_dataset.rename_column("messages", "conversations")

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
                    x for x in config.training.train_dataset.column_names if x != "conversations"
                ],
            )

        tokens = tokens.with_format("torch")

        tokens = DataLoader(
            tokens.select_columns(["input_ids", "attention_mask"]),
            batch_size=config.training.train_batch_size,
            shuffle=False,
            collate_fn=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        )

    # ------------------------------------------------------------------
    # Calibration path for new data-aware methods (wanda, taylor, etc).
    # ------------------------------------------------------------------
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

    if config.prune_method == PruneMethod.MK_PRUNE:
        pass
    elif config.prune_method == PruneMethod.MK_PRUNE_ADJUSTED:
        pass
    elif config.prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2:
        pass
    elif config.prune_method in METHODS_VIA_SCORERS:
        # Scorer-based methods do their work inside the per-layer loop using
        # calibration_stats — nothing to set up here.
        pass
    elif config.prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS:
        if tokenizer is None:
            raise ValueError("Tokenizer is required for this method.")
        
        if config.training is None:
            raise ValueError("Training configuration is required for this method.")

        if config.training.train_dataset is None:
            raise ValueError("Training dataset is required for this method.")

        if "conversations" not in config.training.train_dataset.column_names:
            raise ValueError("Training dataset must have 'conversations' column.")

        hooks = ActivationGradientHooks()
        hooks.register_hooks(model)

        logger.info("Calculating activations and gradients...")

        for batch in tqdm(tokens):
            input_ids = batch["input_ids"].squeeze(1).to(config.device)
            attention_mask = batch["attention_mask"].squeeze(1).to(config.device)

            if config.device == "cuda":
                with torch.amp.autocast(
                    device_type=config.device, dtype=model.dtype
                ):  # Enable automatic mixed precision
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

            input_ids = input_ids.detach().to("cpu")
            attention_mask = attention_mask.detach().to("cpu")

            torch.cuda.empty_cache()
        pass
    else:
        raise ValueError(f"Unknown method: {config.prune_method}")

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

    # Locate the language-model decoder (handles both flat Llama-style models
    # and nested multimodal layouts like Qwen3.5-VL).
    decoder = find_decoder(model)
    decoder_layers = decoder.layers
    decoder_norm = decoder.norm
    mlp_spec = decoder.mlp_spec
    logger.info(
        f"Decoder located at '{decoder.path}' with {len(decoder_layers)} layers"
    )
    if mlp_spec:
        logger.info(
            f"MLP spec: container={mlp_spec.container_names}, "
            f"gate={mlp_spec.gate.names}, up={mlp_spec.up.names}, down={mlp_spec.down.names}"
        )

    # If base model was loaded above, we already have base_gate_weights etc.
    # Otherwise, if a scorer needs base_mlp but none was loaded, error out.
    if config.prune_method in METHODS_NEED_BASE_MODEL and not base_gate_weights:
        raise ValueError(
            f"Pruning method '{config.prune_method}' needs base_model_path but no base model was loaded."
        )

    # Build a resolver from the discovered spec (or default).
    resolver = ModuleSpecResolver(mlp_spec) if mlp_spec else ModuleSpecResolver()

    # loop for each model layer.
    for idx, layer in tqdm(
        enumerate(decoder_layers), total=len(decoder_layers)
    ):
        # Resolve the MLP container and projections structurally.
        projs = resolver.resolve_all(layer)
        mlp = projs["gate_proj"].parent if hasattr(projs["gate_proj"], "parent") else layer.mlp
        # Actually, the resolver returns the nn.Linear modules directly.
        # We need the container (mlp) for the prune_neuron_pairs call.
        # Use the resolver to get the container.
        mlp_container = resolver.resolve_container(layer)

        energy_info = analyze_layer_energy(mlp)

        if config.prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS:
            # Get the activations of the layer.
            name = f"layer_{idx}"
            activations, gradients = hooks.get_layer_statistics(name)

        # For scorer-based methods, compute the per-neuron importance now
        # using the calibration stats for *this* layer.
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
            # Thread the base weight tensors for sft_delta scorers.
            base_gate = base_gate_weights[idx] if base_gate_weights else None
            base_up = base_up_weights[idx] if base_up_weights else None
            base_down = base_down_weights[idx] if base_down_weights else None
            precomputed_importance = spec.fn(
                mlp=mlp,
                parameters=config.parameters,
                stats=layer_stats,
                base_gate=base_gate,
                base_up=base_up,
                base_down=base_down,
            )

        # Call the prune_neiron_pairs with the layers and receiving the pruned.
        new_gate_proj, new_up_proj, new_down_proj, new_size = prune_neuron_pairs(
            mlp,
            config.prune_percent,
            prune_method=config.prune_method,
            use_normalized_weights=config.use_normalized_weights,
            device=config.device,
            target_size=config.target_size,
            use_full_precision=config.use_full_precision,
            gate_up_down_t_weight_weights=config.gate_up_down_weight_weights,
            activations=(
                [activation / (len(config.training.train_dataset) / config.training.train_batch_size) for activation in activations]
                if config.prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS
                else None
            ),
            gradients=(
                [gradient / (len(config.training.train_dataset) / config.training.train_batch_size) for gradient in gradients]
                if config.prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS
                else None
            ),
            parameters=config.parameters,
            precomputed_importance=precomputed_importance,
        )

        if config.use_layer_norm_tweaks:
            # Compute the L1-energy ratio of pruned vs. original MLP weights.
            # Pulled out of the inner `if` so the trailing `model.model.norm`
            # update below sees values from the *last* layer (the previous code
            # only assigned these inside the per-layer branch and the tail
            # update silently reused stale state from layer N-2).
            last_layer_original_sum = (
                torch.abs(mlp.down_proj.weight.data).sum()
                + torch.abs(mlp.up_proj.weight.data).sum()
                + torch.abs(mlp.gate_proj.weight.data).sum()
            )
            last_layer_pruned_sum = (
                torch.abs(new_down_proj.weight.data).sum()
                + torch.abs(new_up_proj.weight.data).sum()
                + torch.abs(new_gate_proj.weight.data).sum()
            )

            # Update the next layer's input_layernorm weights to (partially)
            # compensate for the reduced MLP contribution to the residual stream.
            if idx < len(decoder_layers) - 1:
                decoder_layers[idx + 1].input_layernorm.weight.data *= (
                    1.0
                    + (1.0 - torch.abs(last_layer_pruned_sum / last_layer_original_sum))
                    / config.layer_norm_scale
                )

        # new_gate_proj.weight.data = align_weight_energies(
        #     mlp.gate_proj.weight.data, new_gate_proj.weight.data, method="match_distribution"
        # )[1]

        # new_up_proj.weight.data = align_weight_energies(
        #     mlp.up_proj.weight.data, new_up_proj.weight.data, method="match_distribution"
        # )[1]

        # new_down_proj.weight.data = align_weight_energies(
        #     mlp.down_proj.weight.data, new_down_proj.weight.data, method="match_distribution"
        # )[1]

        # Move old layers to CPU and delete them.
        mlp.gate_proj.weight.data = mlp.gate_proj.weight.data.cpu()
        mlp.up_proj.weight.data = mlp.up_proj.weight.data.cpu()
        mlp.down_proj.weight.data = mlp.down_proj.weight.data.cpu()
        
        del mlp.gate_proj
        del mlp.up_proj
        del mlp.down_proj

        # Replace the Origiginal Layers with Pruned Layers.
        mlp.gate_proj = new_gate_proj
        mlp.up_proj = new_up_proj
        mlp.down_proj = new_down_proj

        pruned_energy_info = analyze_layer_energy(mlp)

        torch.cuda.empty_cache()

        for key in energy_info.keys():
            logger.info(
                f"Layer {idx} energy {key}: {energy_info[key].item()}, pruned energy {key}: {pruned_energy_info[key].item()}, diff: {energy_info[key].item() - pruned_energy_info[key].item()}"
            )

        # new_intermediate_size only needs to be set once
        if new_intermediate_size is None:
            new_intermediate_size = new_size

    if config.use_layer_norm_tweaks and decoder_norm is not None:
        # Update the final RMSNorm using the *last* layer's energy ratio
        # (set on the last loop iteration above).
        decoder_norm.weight.data *= (
            1.0
            + (1.0 - torch.abs(last_layer_pruned_sum / last_layer_original_sum))
            / config.layer_norm_scale
        )

    if config.prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS:
        hooks.remove_hooks()
        torch.cuda.empty_cache()

    # Update the model config file. Multimodal models (e.g. Qwen3.5-VL) store
    # the LM dims under model.config.text_config, while flat decoders put them
    # on model.config directly.
    text_cfg = getattr(model.config, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "intermediate_size"):
        text_cfg.intermediate_size = new_intermediate_size
    else:
        model.config.intermediate_size = new_intermediate_size

    if config.training is not None and config.training.train_epochs > 0 and tokens is not None:
        if config.apply_chat_template:
            # Get the generation prompt from the tokenizer.
            tmp_prompt = [{'role': 'user', 'content': 'prompt'}]
            prompt_without_generation_prompt = tokenizer.apply_chat_template(tmp_prompt, add_generation_prompt=False, tokenize=True)
            prompt_with_generation_prompt = tokenizer.apply_chat_template(tmp_prompt, add_generation_prompt=True, tokenize=True)
            generation_prompt = prompt_with_generation_prompt[len(prompt_without_generation_prompt):]
            print(f"Generation Prompt: {generation_prompt}")

        model = train(model, tokens, config.training, device=config.device, generation_prompt=generation_prompt)

        for layer in decoder_layers:
            pruned_ft_energy_info = analyze_layer_energy(layer.mlp)
            for key in energy_info.keys():
                logger.info(
                    f"Layer {idx} energy {key}: {energy_info[key].item()}, pruned energy {key}: {pruned_energy_info[key].item()}, diff: {energy_info[key].item() - pruned_energy_info[key].item()}, pruned fine-tuned energy {key}: {pruned_ft_energy_info[key].item()}, diff: {energy_info[key].item() - pruned_ft_energy_info[key].item()}"
                )

    # return final_model
    return model


def _build_calibration_dataloader(
    config: PruneConfig, tokenizer: PreTrainedTokenizer
) -> DataLoader:
    """Builds a tokenized DataLoader for the calibration pass.

    Order of preference for the source dataset:
      1. `config.calibration_dataset` if provided
      2. `config.training.train_dataset` as a fallback (consistent with the
         legacy mka2g path that also reuses the training data).
    """
    src_dataset = None
    max_length = config.calibration_max_length
    batch_size = config.calibration_batch_size
    n_samples = config.calibration_dataset_size

    # Ensure the tokenizer can pad — many base-model tokenizers ship without one.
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

    # Mirror the tokenization logic used by the training path.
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