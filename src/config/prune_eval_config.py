from dataclasses import dataclass
from typing import Optional, Union
from datasets import load_dataset, Dataset
from dataset.prepare import prepare_chat, prepare_iio_chat

import logging

logger = logging.getLogger()

@dataclass
class PruneEvalConfig:
    apply_chat_template: bool = False
    cache_dir: Optional[str] = None
    eval_dataset: Optional[Union[str, Dataset]] = None
    eval_dataset_size: Optional[int] = None
    eval_max_length: Optional[int] = 128
    eval_batch_size: Optional[int] = 1

    
    def __post_init__(self):
        if self.eval_dataset is not None and self.eval_dataset_size is None:
            logger.warning("eval_dataset_size is not set. Defaulting to 20.")
            self.eval_dataset_size = 20

        if self.eval_dataset is not None:
            if isinstance(self.eval_dataset, str):
                try:
                    self.eval_dataset = load_dataset(
                        self.eval_dataset,
                        split=f"test[:{self.eval_dataset_size}]",
                        cache_dir=self.cache_dir,
                    )
                except ValueError:
                    # Fallback for train-only datasets: shuffle deterministically with
                    # the same seed (42) and take the tail slice so it is balanced across
                    # categories AND strictly disjoint from train[:calibration_dataset_size].
                    full_ds = load_dataset(
                        self.eval_dataset,
                        split="train",
                        cache_dir=self.cache_dir,
                    ).shuffle(seed=42)
                    n = min(self.eval_dataset_size, len(full_ds))
                    self.eval_dataset = full_ds.select(
                        range(len(full_ds) - n, len(full_ds))
                    )

            if (
                self.apply_chat_template
                and "conversations" not in self.eval_dataset.column_names
            ):
                if "messages" in self.eval_dataset.column_names:
                    self.eval_dataset = self.eval_dataset.rename_column(
                        "messages", "conversations"
                    )
                    self.eval_dataset = prepare_chat(self.eval_dataset)
                elif (
                    "input" not in self.eval_dataset.column_names
                    and "output" not in self.eval_dataset.column_names
                ):
                    raise ValueError(
                        "eval_dataset must have 'conversations', 'messages', or 'input'+'output' columns if apply_chat_template is True."
                    )
                else:
                    self.eval_dataset = prepare_iio_chat(self.eval_dataset)

            elif (
                self.apply_chat_template
                and "conversations" in self.eval_dataset.column_names
            ):
                self.eval_dataset = prepare_chat(self.eval_dataset)

            if (
                not self.apply_chat_template
                and "text" not in self.eval_dataset.column_names
            ):
                raise ValueError(
                    "eval_dataset must have 'text' column if use_chat_template is False."
                )
