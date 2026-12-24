# Fine-Tuning Pipeline

Fine-tunes the Hebrew language model [DictaLM-3.0-1.7B-Instruct](https://huggingface.co/dicta-il/DictaLM-3.0-1.7B-Instruct) with LoRA, then scores its responses for language and answer format. By default the base model is loaded in 4-bit (QLoRA).

The pipeline has two commands:

- **`train`** fine-tunes the model, then saves the LoRA adapter and a training vs validation loss plot.
- **`eval`** generates a response to each evaluation prompt and reports how many are in Hebrew, include a moral, and cite a source.

## Requirements

- Python 3.10+
- An NVIDIA GPU for the default 4-bit setup. If you don't have one, use Google Colab.

## Data

Put three JSONL files in your data folder:

| File | Used for |
|---|---|
| `training.jsonl` | Training |
| `validation.jsonl` | Validation loss after each epoch |
| `eval.jsonl` | Prompts for the `eval` command |

Each line is one conversation in chat format:

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

`eval` uses the **first** message of each line as the prompt, so in `eval.jsonl` it must be the user message, not a system message.

## Run in Google Colab

Choose a GPU under **Runtime > Change runtime type**, then run these cells.

**1. Mount Google Drive**

```python
from google.colab import drive
drive.mount("/content/drive")
```

**2. Get the project**

```python
!git clone -b dev https://github.com/yoavsh1/Fine-Tuning-Pipleline.git /content/project
%cd /content/project
!pip install -r requirements.txt
```

**3. Set the paths** (change them to match your Drive)

```python
import os
os.environ["DATA_DIR"] = "/content/drive/MyDrive/JSONL files"
os.environ["OUTPUT_DIR"] = "/content/drive/MyDrive/finetune-project/checkpoint-train"
```

**4. Train and evaluate**

```python
!python finetune.py --config config.yaml train
!python finetune.py --config config.yaml eval
```

To get code changes you've pushed, run `!git pull`.

## Run locally

```bash
git clone -b dev https://github.com/yoavsh1/Fine-Tuning-Pipleline.git
cd Fine-Tuning-Pipleline
pip install -r requirements.txt

python finetune.py --config config.yaml train
python finetune.py --config config.yaml eval
```

By default, data is read from `data/` and results are written to `outputs/`.

### Options

| Option | Command | Effect |
|---|---|---|
| `--output-dir PATH` | Both; goes before the command name | Overrides `training.output_dir` |
| `--show` | `train` | Also displays the loss plot in a window |
| `--adapter-path PATH` | `eval` | Overrides `model.adapter_path` |

If you train with `--output-dir`, pass the matching `--adapter-path` to `eval`, because `eval` otherwise looks for the adapter in `OUTPUT_DIR`:

```bash
python finetune.py --config config.yaml --output-dir runs/test train
python finetune.py --config config.yaml --output-dir runs/test eval --adapter-path runs/test/final_adapter
```

## Configuration

### Environment variables

Set these in the environment or in a `.env` file in the project root. All are optional. Don't commit `.env`, as it can contain your token.

| Variable | Default | Purpose |
|---|---|---|
| `DATA_DIR` | `<project>/data` | Folder with the JSONL files |
| `OUTPUT_DIR` | `<project>/outputs` | Folder for checkpoints and results |
| `HF_TOKEN` | None | Hugging Face token, for gated or private models |
| `SEED` | `42` | Random seed |
| `MOUNT_DRIVE` | `false` | Mounts Google Drive from the script. Leave it off when using `!python` in Colab and mount Drive in a cell instead. |

### `config.yaml`

`${VAR}` references are replaced with environment variables.

| Section | Contents |
|---|---|
| `model` | Base model, adapter path and 4-bit loading |
| `data` | Dataset paths |
| `lora` | Arguments for `peft.LoraConfig` |
| `training` | Arguments for `trl.SFTConfig` |
| `generation` | Arguments for `model.generate`, used by `eval` |

The last three are passed straight through, so you can add any argument those APIs accept without changing code.

## Output

Written to `OUTPUT_DIR`:

| Path | Contents |
|---|---|
| `checkpoint-*/` | A checkpoint for each epoch |
| `final_adapter/` | The adapter with the lowest validation loss |
| `loss_curve.png` | Training vs validation loss |
| `eval_results.json` | Evaluation summary and every response |

### Evaluation metrics

| Metric | Share of responses that |
|---|---|
| `hebrew_pass_rate` | Are detected as Hebrew |
| `moral_rate` | Contain "המוסר" ("the moral") |
| `citation_rate` | Contain "בספר" ("in the book") or "במגילת" ("in the scroll of") |

The last two only check that the words appear. They don't measure whether an answer is correct or a citation is real.

## Project structure

```
├── finetune.py             # Command-line entry point
├── config.yaml             # Model, data, LoRA, training and generation settings
├── requirements.txt
└── finetune_pipeline/
    ├── config.py           # Environment variables, constants and config loading
    ├── model.py            # Loads the tokenizer, base model and adapter
    ├── training.py         # LoRA training and the loss plot
    └── evaluation.py       # Response generation and scoring
```
