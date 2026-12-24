"""Generating responses with the fine-tuned model and scoring them (Hebrew + answer format)."""
import json
from tqdm import tqdm
import torch
from langdetect import DetectorFactory, LangDetectException, detect

from finetune_pipeline import config

DetectorFactory.seed = config.SEED  # langdetect is random without a fixed seed


def load_eval_prompts(path: str) -> list[str]:
    """Read the prompts from a chat-format JSONL file.

    Args:
        path: JSONL file where each line has a `messages` list.

    Returns:
        The content of the first message of every line.
    """
    prompts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                prompts.append(json.loads(line)["messages"][0]["content"])
    return prompts


def is_hebrew(text: str) -> bool:
    """Check whether a text is detected as Hebrew.

    Args:
        text: The text to check.

    Returns:
        True if langdetect detects Hebrew, False otherwise (including empty text).
    """
    try:
        return detect(text) == config.HEBREW_LANG_CODE
    except LangDetectException:
        return False


def check_format(text: str) -> dict[str, bool]:
    """Check whether a response contains the expected answer parts.

    Args:
        text: The model response.

    Returns:
        A dict with `has_moral` and `has_book_citation` flags.
    """
    return {
        "has_moral": config.MORAL_MARKER in text,
        "has_book_citation": any(marker in text for marker in config.CITATION_MARKERS),
    }


class Generator:
    """Generates chat responses from a model.

    Attributes:
        model: The causal LM.
        tokenizer: Its tokenizer (must have a chat template).
        generation_kwargs: Default keyword arguments for `model.generate`.
    """

    def __init__(self, model, tokenizer, **generation_kwargs):
        """Initialize the generator.

        Args:
            model: The causal LM.
            tokenizer: Its tokenizer.
            **generation_kwargs: Defaults for `model.generate`, e.g. `max_new_tokens`
                (the `generation:` section of config.yaml). Greedy decoding by default.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.generation_kwargs = {"do_sample": False, **generation_kwargs}

    def generate(self, prompt: str, **overrides) -> str:
        """Generate a response to a single user message.

        Args:
            prompt: The user message.
            **overrides: Keyword arguments that override `generation_kwargs` for this call.

        Returns:
            The generated response, without the prompt.
        """
        messages = [{"role": "user", "content": prompt}]
        inputs = self.tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=True, return_dict=True
        ).to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **{**self.generation_kwargs, **overrides})
        input_len = inputs["input_ids"].shape[-1]
        return self.tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)


class Evaluator:
    """Runs eval prompts through a Generator and scores the responses.

    Attributes:
        generator: The generator used to produce responses.
    """

    def __init__(self, generator: Generator):
        """Initialize the evaluator.

        Args:
            generator: The generator used to produce responses.
        """
        self.generator = generator

    def evaluate_prompt(self, prompt: str) -> dict:
        """Generate a response to one prompt and score it.

        Args:
            prompt: The user message.

        Returns:
            A dict with the prompt, the response, `passes` (is Hebrew),
            and the `check_format` flags.
        """
        response = self.generator.generate(prompt)
        return {
            "prompt": prompt,
            "response": response,
            "passes": is_hebrew(response),
            **check_format(response),
        }

    def run(self, prompts: list[str]) -> dict:
        """Evaluate all prompts.

        Args:
            prompts: The user messages to evaluate.

        Returns:
            A dict with `summary` (the Hebrew, moral and citation rates)
            and `results` (one dict per prompt, see `evaluate_prompt`).
        """
        results = [self.evaluate_prompt(p) for p in tqdm(prompts, desc="Evaluating")]
        n = len(results) or 1
        summary = {
            "hebrew_pass_rate": sum(r["passes"] for r in results) / n,
            "moral_rate": sum(r["has_moral"] for r in results) / n,
            "citation_rate": sum(r["has_book_citation"] for r in results) / n,
        }
        return {"summary": summary, "results": results}
