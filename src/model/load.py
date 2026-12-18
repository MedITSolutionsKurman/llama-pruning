from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from typing import Optional, Union
from torch import dtype

import torch
import bitsandbytes as bnb
from logging import getLogger

logger = getLogger()


def _resolve_model_class(model_name: str, cache_dir: Optional[str] = None):
    """Pick the right AutoModel* class for this model.

    Multimodal models (e.g. Qwen3.5-VL) don't load via AutoModelForCausalLM —
    they need AutoModelForImageTextToText (or similar). We probe the config's
    architecture and pick accordingly. Falls back to AutoModel if no specific
    head class is needed.
    """
    cfg = AutoConfig.from_pretrained(model_name, cache_dir=cache_dir)
    archs = getattr(cfg, "architectures", None) or []
    arch = archs[0] if archs else ""

    # Image-text-to-text / VLM family
    if "ConditionalGeneration" in arch or "ImageTextToText" in arch or "VLForConditionalGeneration" in arch:
        try:
            from transformers import AutoModelForImageTextToText
            return AutoModelForImageTextToText
        except ImportError:
            return AutoModel

    return AutoModelForCausalLM


# Load the model and tokenizer.
def load_model(
    model_name: str,
    device: str = "cuda",
    dtype: Optional[Union[str, dtype]] = torch.float32,
    cache_dir: Optional[str] = None,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Loads the model and tokenizer.

    Args:
    - model_name: Name of the model to load.
    - dtype: Data type to use.
    - cache_dir: Directory to cache the model.

    Returns:
    - model: Model loaded.
    - tokenizer: Tokenizer loaded.
    """
    # Load the model and tokenizer.

    if load_in_4bit or load_in_8bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
        )
    else:
        quantization_config = None


    model_cls = _resolve_model_class(model_name, cache_dir=cache_dir)
    logger.info(f"Loading {model_name} via {model_cls.__name__}")

    model = model_cls.from_pretrained(
        model_name, torch_dtype=dtype, cache_dir=cache_dir, device_map=device, quantization_config=quantization_config
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    return model, tokenizer
