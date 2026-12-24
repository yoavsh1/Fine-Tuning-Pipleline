"""Global settings from the environment (.env) and the typed config loaded from config.yaml."""
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# --- Environment -------------------------------------------------------------
# Defaults are exported back into os.environ so config.yaml can use ${DATA_DIR} etc.
os.environ.setdefault("DATA_DIR", str(PROJECT_ROOT / "data"))
os.environ.setdefault("OUTPUT_DIR", str(PROJECT_ROOT / "outputs"))

DATA_DIR = Path(os.environ["DATA_DIR"])
OUTPUT_DIR = Path(os.environ["OUTPUT_DIR"])
HF_TOKEN = os.getenv("HF_TOKEN") or None
MOUNT_DRIVE = os.getenv("MOUNT_DRIVE", "false").lower() == "true"
SEED = int(os.getenv("SEED", "42"))

# --- Evaluation constants ----------------------------------------------------
HEBREW_LANG_CODE = "he"
MORAL_MARKER = "המוסר"
CITATION_MARKERS = ("בספר", "במגילת")

# --- Output file names -------------------------------------------------------
LOSS_PLOT_FILENAME = "loss_curve.png"
EVAL_RESULTS_FILENAME = "eval_results.json"
FINAL_ADAPTER_DIRNAME = "final_adapter"


@dataclass
class ModelConfig:
    """The `model:` section of config.yaml.

    Attributes:
        name: Hugging Face model id of the base model.
        adapter_path: Directory of a trained LoRA adapter, used by `eval`.
        load_in_4bit: Whether to load the base model quantized to 4-bit (NF4).
    """

    name: str
    adapter_path: str | None = None
    load_in_4bit: bool = True


@dataclass
class DataConfig:
    """The `data:` section of config.yaml.

    Attributes:
        train_path: JSONL file with the training examples.
        val_path: JSONL file with the validation examples.
        eval_path: JSONL file with the prompts used by `eval`.
    """

    train_path: str
    val_path: str
    eval_path: str | None = None


@dataclass
class PipelineConfig:
    """The whole config.yaml.

    `lora`, `training` and `generation` are passed as-is to `peft.LoraConfig`,
    `trl.SFTConfig` and `model.generate`, so any argument those accept can be
    added to config.yaml without changing code.

    Attributes:
        model: Base model and adapter settings.
        data: Dataset paths.
        lora: Keyword arguments for `peft.LoraConfig`.
        training: Keyword arguments for `trl.SFTConfig`.
        generation: Keyword arguments for `model.generate`.
    """

    model: ModelConfig
    data: DataConfig
    lora: dict = field(default_factory=dict)
    training: dict = field(default_factory=dict)
    generation: dict = field(default_factory=dict)

    @property
    def output_dir(self) -> Path:
        """Directory for checkpoints, plots and results (`training.output_dir`, else OUTPUT_DIR)."""
        return Path(self.training.get("output_dir", OUTPUT_DIR))


def load_config(path: str | Path) -> PipelineConfig:
    """Load config.yaml, replacing ${VAR} references with environment variables.

    Args:
        path: Path to the YAML config file.

    Returns:
        The parsed pipeline config.

    Raises:
        KeyError: If the `model` or `data` section is missing.
        TypeError: If a section has an unknown or missing required field.
    """
    text = os.path.expandvars(Path(path).read_text(encoding="utf-8"))
    raw = yaml.safe_load(text)
    return PipelineConfig(
        model=ModelConfig(**raw["model"]),
        data=DataConfig(**raw["data"]),
        lora=raw.get("lora", {}),
        training=raw.get("training", {}),
        generation=raw.get("generation", {}),
    )
