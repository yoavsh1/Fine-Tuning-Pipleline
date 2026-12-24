"""Loading the tokenizer, the (quantized) base model, and trained LoRA adapters."""
import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from finetune_pipeline import config
from finetune_pipeline.config import ModelConfig


def load_tokenizer(model_cfg: ModelConfig) -> PreTrainedTokenizerBase:
    """Load the tokenizer of the base model.

    Args:
        model_cfg: Model settings from the config.

    Returns:
        The Hugging Face tokenizer.
    """
    # PyCharm wrongly infers None here; every path of AutoTokenizer.from_pretrained returns or raises.
    # noinspection PyNoneFunctionAssignment,PyTypeChecker
    return AutoTokenizer.from_pretrained(model_cfg.name, token=config.HF_TOKEN)


def load_base_model(model_cfg: ModelConfig) -> PreTrainedModel:
    """Load the base causal LM, quantized to 4-bit NF4 if `load_in_4bit` is set.

    Args:
        model_cfg: Model settings from the config.

    Returns:
        The base model, placed on the available devices.
    """
    quantization_config = None
    if model_cfg.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    return AutoModelForCausalLM.from_pretrained(
        model_cfg.name,
        quantization_config=quantization_config,
        device_map="auto",
        token=config.HF_TOKEN,
    )


def load_model_with_adapter(
    model_cfg: ModelConfig, adapter_path: str | None = None
) -> tuple[PeftModel, PreTrainedTokenizerBase]:
    """Load the base model with a trained LoRA adapter on top, in eval mode.

    Args:
        model_cfg: Model settings from the config.
        adapter_path: Adapter directory. Defaults to `model_cfg.adapter_path`.

    Returns:
        A `(model, tokenizer)` tuple.

    Raises:
        ValueError: If no adapter path is given or configured.
    """
    adapter_path = adapter_path or model_cfg.adapter_path
    if not adapter_path:
        raise ValueError("No adapter path: set model.adapter_path in the config or pass --adapter-path")

    tokenizer = load_tokenizer(model_cfg)
    model = PeftModel.from_pretrained(load_base_model(model_cfg), adapter_path)
    model.eval()
    return model, tokenizer
