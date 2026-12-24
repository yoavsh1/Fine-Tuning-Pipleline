"""LoRA fine-tuning with TRL's SFTTrainer, and the training vs validation loss plot."""
from pathlib import Path

import matplotlib.pyplot as plt
from datasets import Dataset, load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from finetune_pipeline import config
from finetune_pipeline.config import PipelineConfig
from finetune_pipeline.model import load_base_model, load_tokenizer


def load_jsonl_dataset(path: str) -> Dataset:
    """Load a JSONL file as a Hugging Face dataset.

    Args:
        path: Path to the JSONL file.

    Returns:
        The dataset (all rows in a single split).
    """
    return load_dataset("json", data_files=path, split="train")


class FineTuner:
    """Fine-tunes the base model with LoRA, using the settings in config.yaml.

    Attributes:
        cfg: The pipeline config.
        trainer: The SFTTrainer, created by `build()` (None until then).
    """

    def __init__(self, cfg: PipelineConfig):
        """Initialize the fine-tuner.

        Args:
            cfg: The pipeline config.
        """
        self.cfg = cfg
        self.trainer: SFTTrainer | None = None

    def build(self) -> SFTTrainer:
        """Load the model, tokenizer and datasets, and create the SFTTrainer.

        Returns:
            The configured trainer (also stored in `self.trainer`).
        """
        trainer = SFTTrainer(
            model=load_base_model(self.cfg.model),
            processing_class=load_tokenizer(self.cfg.model),
            train_dataset=load_jsonl_dataset(self.cfg.data.train_path),
            eval_dataset=load_jsonl_dataset(self.cfg.data.val_path),
            peft_config=LoraConfig(**self.cfg.lora),
            args=SFTConfig(seed=config.SEED, **self.cfg.training),
        )
        self.trainer = trainer
        return trainer

    def train(self) -> Path:
        """Train the model and save the final (best) adapter.

        Calls `build()` first if it has not been called yet.

        Returns:
            The directory the adapter was saved to.
        """
        trainer = self.trainer or self.build()
        trainer.train()
        adapter_dir = self.cfg.output_dir / config.FINAL_ADAPTER_DIRNAME
        trainer.save_model(str(adapter_dir))
        return adapter_dir

    @property
    def log_history(self) -> list[dict]:
        """The trainer's logged metrics per step, or an empty list before training."""
        return self.trainer.state.log_history if self.trainer else []


def plot_loss(log_history: list[dict], save_path: Path, show: bool = False) -> Path:
    """Plot training vs validation loss and save it as an image.

    Args:
        log_history: The trainer's `state.log_history`.
        save_path: Where to save the image. Parent directories are created.
        show: Also display the plot in a window.

    Returns:
        The path the image was saved to.
    """
    train_steps = [x["step"] for x in log_history if "loss" in x]
    train_loss = [x["loss"] for x in log_history if "loss" in x]
    eval_steps = [x["step"] for x in log_history if "eval_loss" in x]
    eval_loss = [x["eval_loss"] for x in log_history if "eval_loss" in x]

    plt.figure(figsize=(8, 5))
    plt.plot(train_steps, train_loss, label="Training Loss")
    plt.plot(eval_steps, eval_loss, label="Validation Loss", marker="o")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
    return save_path
