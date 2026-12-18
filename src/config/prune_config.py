from dataclasses import dataclass, field
from typing import Optional, List, Union
from config.prune_grid_search_config import PruneGridSearchConfig
from config.prune_method import (
    ALL_PRUNE_METHODS,
    PruneMethod,
    PRUNE_METHOD_ALIASES,
    METHODS_NEED_CALIBRATION,
    METHODS_NEED_BASE_MODEL,
)
from dataset.map import map_iio, map_conversations
from dataset.prepare import prepare_chat, prepare_iio_chat
from datasets import load_dataset, Dataset
from config.prune_ft_config import PruneFTConfig
from config.prune_eval_config import PruneEvalConfig
from config.method_config import MethodConfig

import logging
import os

logger = logging.getLogger()


# Dataclass to store the prune configuration.
@dataclass
class PruneConfig:
    model_name: str = "meditsolutions/Llama-3.2-SUN-1B-chat"
    dtype: str = "float32"
    device: str = "cuda"
    output: str = "results/pruned_model"
    apply_chat_template: bool = False
    prompt: str = "What is the capital of France?"
    max_new_tokens: int = 50
    prune_percent: float = 0.2
    prune_method: str = "mk_prune"
    use_normalized_weights: bool = False
    use_layer_norm_tweaks: bool = False
    layer_norm_scale: float = 4.0
    log_dir: str = "logs"
    stop_logging: bool = False
    test_only: bool = False
    print_summary: bool = False
    quiet: bool = False
    cache_dir: Optional[str] = None
    target_size: Optional[int] = None
    use_full_precision: bool = False
    gate_up_down_weight_weights: Optional[List[float]] = field(
        default_factory=lambda: [1.0, 1.0, 1.0]
    )
    training: Optional[PruneFTConfig] = None
    eval: Optional[PruneEvalConfig] = None
    parameters: Optional[MethodConfig] = None
    grid_search: Optional[PruneGridSearchConfig] = None
    # Optional calibration dataset for data-aware scorers (wanda, taylor, ...).
    # If left None and a data-aware method is selected, the training dataset
    # is reused for calibration.
    calibration_dataset: Optional[Union[str, Dataset]] = None
    calibration_dataset_size: int = 64
    calibration_max_length: int = 512
    calibration_batch_size: int = 1
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    seed: int = 42
    # Path to the *base* (pre-SFT) model for sft_delta / sft_movement / sft_obs.
    # The current model_name is treated as the post-trained (final) model.
    base_model_path: Optional[str] = None
    # Closed-form Ridge compensation for down_proj using Gram matrix G = Z^T Z.
    use_ridge_reconstruction: bool = False
    ridge_damping: float = 0.5
    # Layer-by-layer sequential calibration so each layer calibrates on already
    # pruned upstream outputs and holds only one Gram matrix in memory at a time.
    sequential_calibration: bool = False
    # Balance between foundational score (1 - beta) and SFT-delta score (beta)
    # in hybrid scorers (sft_obs, sft_wanda, sft_delta_magnitude).
    sft_delta_beta: float = 0.15
    # Hybrid depth pruning: number of decoder layers to drop before MLP width pruning.
    prune_layers: int = 0
    depth_prune_strategy: str = "greedy_loss"
    protect_first_layers: int = 1
    protect_last_layers: int = 1

    def __post_init__(self):
        # Resolve aliases (mk, mka, mka2, mka2g, wd, tl, ...) to canonical names.
        if self.prune_method in PRUNE_METHOD_ALIASES:
            self.prune_method = PRUNE_METHOD_ALIASES[self.prune_method]

        # Validate against the known set of canonical method names.
        if self.prune_method not in ALL_PRUNE_METHODS:
            raise ValueError(f"Unknown prune method: {self.prune_method}")

        # mka2g (legacy gradient method) still needs the training dataset for
        # its activation/gradient capture.
        if self.prune_method == PruneMethod.MK_PRUNE_ADJUSTED_2_WITH_GRADIENTS:
            if self.training is None or self.training.train_dataset is None:
                raise ValueError(
                    "train_dataset with `conversations` column is required for this method if use_chat_template is True. `text` column is required otherwise."
                )

        # Data-aware methods (or Ridge / depth pruning) require a calibration_dataset
        # or fall back to the training dataset.
        if (
            self.prune_method in METHODS_NEED_CALIBRATION
            or self.use_ridge_reconstruction
            or self.prune_layers > 0
        ):
            has_calib = self.calibration_dataset is not None
            has_train = (
                self.training is not None and self.training.train_dataset is not None
            )
            if not (has_calib or has_train):
                raise ValueError(
                    f"Pruning method '{self.prune_method}' (ridge={self.use_ridge_reconstruction}, "
                    f"prune_layers={self.prune_layers}) requires a calibration_dataset "
                    "(or a training dataset to reuse for calibration)."
                )

        if self.prune_layers < 0:
            raise ValueError("prune_layers must be >= 0.")
        if self.depth_prune_strategy not in {"greedy_loss", "greedy_kl", "iterative_bi", "bi"}:
            raise ValueError(f"Unknown depth_prune_strategy: {self.depth_prune_strategy}")
        if self.ridge_damping <= 0:
            raise ValueError("ridge_damping must be greater than 0.")
        if not (0.0 <= self.sft_delta_beta <= 1.0):
            raise ValueError("sft_delta_beta must be between 0 and 1.")

        # SFT-delta methods require a base model path.
        if self.prune_method in METHODS_NEED_BASE_MODEL:
            if not self.base_model_path:
                raise ValueError(
                    f"Pruning method '{self.prune_method}' requires --base_model_path "
                    "(the base / pre-SFT model to compute weight deltas against)."
                )
            if self.base_model_path == self.model_name:
                raise ValueError(
                    f"base_model_path must differ from model_name (the final / post-trained model)."
                )

        # Validate parameters
        if self.use_layer_norm_tweaks and self.layer_norm_scale <= 0:
            raise ValueError("layer_norm_scale must be greater than 0.")

        if self.gate_up_down_weight_weights is not None:
            if len(self.gate_up_down_weight_weights) != 3:
                raise ValueError("gate_up_down_weight_weights must have 3 values.")
            if any(w < 0 for w in self.gate_up_down_weight_weights):
                raise ValueError("gate_up_down_weight_weights must be non-negative")

        if self.target_size is not None:
            if self.target_size <= 0:
                raise ValueError("target_size must be greater than 0.")

        if self.prune_percent < 0 or self.prune_percent > 1.0:
            raise ValueError("prune_percent must be between 0 and 1")

        if self.max_new_tokens <= 10:
            raise ValueError("max_new_tokens must be greater than 10")

        if self.cache_dir is not None:
            if not os.path.exists(self.cache_dir):
                raise ValueError("cache_dir does not exist.")

        if not os.path.exists(self.output):
            os.makedirs(self.output)

        # if self.train_dataset is not None and self.train_dataset_size is None:
        #     logger.warning("train_dataset_size is not set. Defaulting to 20.")
        #     self.train_dataset_size = 20

        # if self.train_dataset is not None:
        #     self.train_dataset = load_dataset(
        #         self.train_dataset,
        #         split=f"train[:{self.train_dataset_size}]",
        #         cache_dir=self.cache_dir,
        #     )

        #     if (
        #         self.apply_chat_template
        #         and "conversations" not in self.train_dataset.column_names
        #     ):
        #         if (
        #             "input" not in self.train_dataset.column_names
        #             and "output" not in self.train_dataset.column_names
        #         ):
        #             raise ValueError(
        #                 "train_dataset must have 'conversations' or 'input' and 'output' columns if use_chat_template is True."
        #             )
        #         else:
        #             self.train_dataset = prepare_iio_chat(self.train_dataset)

        #     elif (
        #         self.apply_chat_template
        #         and "conversations" in self.train_dataset.column_names
        #     ):
        #         self.train_dataset = prepare_chat(self.train_dataset)

        #     if (
        #         not self.apply_chat_template
        #         and "text" not in self.train_dataset.column_names
        #     ):
        #         raise ValueError(
        #             "train_dataset must have 'text' column if use_chat_template is False."
        #         )

        # if self.eval_dataset is not None and self.eval_dataset_size is None:
        #     logger.warning("eval_dataset_size is not set. Defaulting to 20.")
        #     self.eval_dataset_size = 20

        # if self.eval_dataset is not None:
        #     self.eval_dataset = load_dataset(
        #         self.eval_dataset,
        #         split=f"test[:{self.eval_dataset_size}]",
        #         cache_dir=self.cache_dir,
        #     )

        #     if (
        #         self.apply_chat_template
        #         and "conversations" not in self.eval_dataset.column_names
        #     ):
        #         if (
        #             "input" not in self.eval_dataset.column_names
        #             and "output" not in self.eval_dataset.column_names
        #         ):
        #             raise ValueError(
        #                 "eval_dataset must have 'conversations' or 'input' and 'output' columns if use_chat_template is True."
        #             )
        #         else:
        #             self.eval_dataset = prepare_iio_chat(self.eval_dataset)

        #     elif (
        #         self.apply_chat_template
        #         and "conversations" in self.eval_dataset.column_names
        #     ):
        #         self.eval_dataset = prepare_chat(self.eval_dataset)

        #     if (
        #         not self.apply_chat_template
        #         and "text" not in self.eval_dataset.column_names
        #     ):
        #         raise ValueError(
        #             "eval_dataset must have 'text' column if use_chat_template is False."
        #         )

        if self.grid_search is not None and self.eval is None:
            raise ValueError("Grid search (AutoML) requires an eval_dataset.")
