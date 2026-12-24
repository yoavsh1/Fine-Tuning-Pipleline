"""Command-line entry point for the fine-tuning pipeline.

Usage:
    python finetune.py --config config.yaml train [--show]
    python finetune.py --config config.yaml eval [--adapter-path PATH]
"""
import argparse
import json

from finetune_pipeline import config
from finetune_pipeline.config import PipelineConfig, load_config


def mount_drive_if_needed() -> None:
    """Mount Google Drive at /content/drive when MOUNT_DRIVE=true (Colab only)."""
    if config.MOUNT_DRIVE:
        # noinspection PyUnresolvedReferences
        from google.colab import drive  # only available inside Colab

        drive.mount("/content/drive")


def cmd_train(cfg: PipelineConfig, args: argparse.Namespace) -> None:
    """Fine-tune the model, then save the adapter and the loss plot.

    Args:
        cfg: The pipeline config.
        args: Parsed CLI arguments (uses `show`).
    """
    from finetune_pipeline.training import FineTuner, plot_loss

    tuner = FineTuner(cfg)
    adapter_dir = tuner.train()
    print(f"Adapter saved to {adapter_dir}")

    plot_path = plot_loss(tuner.log_history, cfg.output_dir / config.LOSS_PLOT_FILENAME, show=args.show)
    print(f"Loss plot saved to {plot_path}")


def cmd_eval(cfg: PipelineConfig, args: argparse.Namespace) -> None:
    """Generate responses for the eval prompts, print the scores and save the full results.

    Args:
        cfg: The pipeline config.
        args: Parsed CLI arguments (uses `adapter_path`).

    Raises:
        ValueError: If `data.eval_path` is not set in the config.
    """
    from finetune_pipeline.evaluation import Evaluator, Generator, load_eval_prompts
    from finetune_pipeline.model import load_model_with_adapter

    if not cfg.data.eval_path:
        raise ValueError("data.eval_path is not set in the config")

    model, tokenizer = load_model_with_adapter(cfg.model, args.adapter_path)
    evaluator = Evaluator(Generator(model, tokenizer, **cfg.generation))
    report = evaluator.run(load_eval_prompts(cfg.data.eval_path))

    for name, value in report["summary"].items():
        print(f"{name}: {value:.1%}")

    results_path = cfg.output_dir / config.EVAL_RESULTS_FILENAME
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Full results saved to {results_path}")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with the `train` and `eval` subcommands.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(description="Fine-tuning pipeline")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--output-dir", help="Override training.output_dir from the config")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Fine-tune with LoRA and plot train vs val loss")
    train.add_argument("--show", action="store_true", help="Also display the plot window")
    train.set_defaults(func=cmd_train)

    evaluate = sub.add_parser("eval", help="Generate on eval prompts and score the responses")
    evaluate.add_argument("--adapter-path", help="Override model.adapter_path from the config")
    evaluate.set_defaults(func=cmd_eval)
    return parser


def main() -> None:
    """Parse the CLI arguments, load the config and run the chosen subcommand."""
    args = build_parser().parse_args()
    mount_drive_if_needed()

    cfg = load_config(args.config)
    if args.output_dir:
        cfg.training["output_dir"] = args.output_dir

    args.func(cfg, args)


if __name__ == "__main__":
    main()
