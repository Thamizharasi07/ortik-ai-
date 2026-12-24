# ORTIK AI

A standalone, self-hosted conversational language model project. ORTIK AI is fine-tuned locally with LoRA/QLoRA and runs entirely on your own hardware — no external AI API dependencies at inference time.

> **Current status: V0.1 — working pipeline + CPU smoke model.** This repository contains the complete, tested development pipeline (dataset preparation, validation gate, LoRA/QLoRA training, evaluation, versioned model storage, terminal chat). The included `v0.1-smoke` weights are a real but tiny fine-tune (OPT-125M, 40 steps, 45 sample conversations) that proves the pipeline end to end. It is **not** yet conversationally capable. Reaching V1 conversational quality requires the GPU profile and a larger, properly licensed conversation dataset (see [Road to V1](#road-to-v1)).

## Hardware-aware configuration

The training script auto-detects your hardware and selects a profile from `config/profiles/`:

| Profile | Base model | License | Use when |
| --- | --- | --- | --- |
| `cpu-smoke` | `facebook/opt-125m` | MIT | CPU only, low RAM — pipeline verification |
| `cpu-standard` | `facebook/opt-1.3b` | MIT | CPU only, ≥16 GB RAM |
| `gpu-small-lora` | `facebook/opt-1.3b` | MIT | Any CUDA GPU, LoRA fp16 |
| `gpu-mistral-qlora` | `mistralai/Mistral-7B-v0.1` | Apache-2.0 | CUDA GPU with ≥20 GB VRAM — V1 training, QLoRA 4-bit |

Override with `--config <profile>` or `--base-model <hf-model-id>`.

## Project structure

```
config/profiles/     Hardware-specific model and training configurations
datasets/            Raw + processed datasets, pipeline.py, validate.py (validation gate)
tokenizer/           Saved tokenizer configurations per model version
models/base/         Hugging Face base-model cache
models/ortik-ai/     Versioned custom weights (adapter/ and optional merged/), current.json pointer
training/train.py    LoRA/QLoRA training: checkpoints, resume, eval, export, version management
evaluation/evaluate.py  Base-vs-fine-tuned comparison on the independent test split
inference/           Conversation engine (context window, streaming, sampling) + terminal chat
checkpoints/         Training checkpoints per version
logs/                Training/inference logs; opt-in conversation log (never auto-used for training)
scripts/             setup.sh, export_gguf.py (optional GGUF export via llama.cpp)
tests/               Automated tests
ortik/               Shared library: hardware detection, text cleaning, conversation formatting, versioning
```

## Installation

```bash
# CPU (default)
pip3 install torch --index-url https://download.pytorch.org/whl/cpu
pip3 install -r requirements.txt

# GPU: install the CUDA build of torch first, matching your CUDA version,
# e.g. pip3 install torch --index-url https://download.pytorch.org/whl/cu121
# QLoRA additionally requires: pip3 install bitsandbytes
```

Or run `bash scripts/setup.sh` (installs deps, prepares the sample dataset, runs the tests).

## Quickstart

```bash
# 1. Prepare datasets (JSON, JSONL and CSV supported; --input is repeatable)
python3 datasets/pipeline.py --input datasets/raw/sample_conversations.jsonl

# 2. Validate the processed dataset (required gate before retraining)
python3 datasets/validate.py --min-train 10

# 3. Train (auto-selects a profile from your hardware)
python3 training/train.py --validate-gate --merge

# 4. Evaluate the fine-tuned version against its base model on the test split
python3 evaluation/evaluate.py --version current

# 5. Chat in the terminal
python3 inference/chat.py
# or a single turn:
python3 inference/chat.py --demo "Hello, how are you?"
```

### Dataset format

Each example is a conversation with alternating `user`/`assistant` roles, starting with `user` and ending with `assistant` (multi-turn supported):

```json
{"id": "en-001", "messages": [{"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hi there! How can I help you today?"}]}
```

- `.json` — a list of examples (or `{"examples": [...]}`)
- `.jsonl` — one example per line
- `.csv` — either a `messages` column containing JSON, or `user`/`assistant` columns (optional `id`, `language`)

The pipeline cleans and normalizes text, removes invalid examples and duplicates, detects language (`en`, `ta`, `ta-en`), tokenizes, and splits into train/validation/test. The sample dataset in `datasets/raw/` is original content written for this project and dedicated to the public domain (CC0). **When adding your own data, verify dataset licenses before use.**

### Training options

```bash
# Full GPU V1 run
python3 training/train.py --config gpu-mistral-qlora --validate-gate --merge

# Resume from a checkpoint
python3 training/train.py --config gpu-mistral-qlora --resume-from latest

# Incremental fine-tune with a new validated dataset (creates a new version)
python3 training/train.py --config gpu-mistral-qlora --dataset datasets/processed-v2 --validate-gate --version-name v0.2

# Roll back the current model pointer to the previous version
python3 -c "from ortik import modelio; print('rolled back to', modelio.rollback('models'))"
```

Training loss and validation loss are logged to console and checkpoints under `checkpoints/<version>/`. Each version records its base model, metrics and dataset in `models/ortik-ai/<version>/version.json`; `current.json` points at the active version. Adapter weights and an optional merged full model are saved in Safetensors format.

### Inference options

```bash
python3 inference/chat.py --version v0.1-smoke           # specific version
python3 inference/chat.py --temperature 0.7 --max-new-tokens 96
python3 inference/chat.py --no-stream                    # non-streaming replies
python3 inference/chat.py --log                          # opt-in conversation logging
```

Terminal commands: `/reset` clears context, `/quit` exits. The engine manages multi-turn history, truncates the context window from the oldest turns, and uses temperature, top-p, repetition penalty and no-repeat-n-gram sampling. It falls back to CPU automatically when no GPU is present. The system prompt always discloses the underlying base model — ORTIK AI never hides its model origin.

### Optional local web UI

```bash
pip3 install -r requirements-ui.txt
python3 inference/ui.py                          # http://127.0.0.1:7860
python3 inference/ui.py --version v0.1-smoke --port 7861
```

The web UI streams responses in the browser and supports clearing the conversation. It binds to `127.0.0.1` and public sharing is disabled — it is only reachable on your own machine.

### Optional GGUF export

```bash
python3 scripts/export_gguf.py --model models/ortik-ai/v0.1-smoke/merged \
  --output models/ortik-ai/v0.1-smoke/ortik.gguf \
  --llama-cpp /path/to/llama.cpp --outtype q4_0
```

### Verified smoke-run results

Measured on the development machine (5 CPU cores, 5.9 GB RAM, no GPU, profile `cpu-smoke`):

- Training: 40 LoRA steps on 37 train examples — final `train_loss` 1.677, `eval_loss` 1.490
- Held-out test split (4 examples, full-sequence loss): base perplexity 60.5 vs fine-tuned 65.8 — **not yet an improvement**; the fine-tune optimized assistant-only loss on very little data
- Chat: streaming, multi-turn context and `/reset` verified end to end; responses are incoherent at this scale, as expected
- `pytest`: 27 unit tests passed, plus the opt-in end-to-end training test

## Evaluation

`evaluation/evaluate.py` reports, on the held-out test split:

- mean loss and perplexity of the base model vs the fine-tuned version
- side-by-side generated responses for the same prompts
- average response length, distinct-1 (lexical diversity), repeated-trigram ratio and empty-response count

Reports are written to `evaluation/results/<version>.json`. All numbers are measured locally; none are fabricated.

## Tests

```bash
python3 -m pytest tests/ -q                    # fast unit tests
ORTIK_SLOW_TESTS=1 python3 -m pytest tests/ -q # includes end-to-end training smoke test
```

## Safety and data governance

- Chat logging is **opt-in** (`--log`) and conversations are **never** used for training automatically.
- Retraining requires an explicit command and a dataset that passes `datasets/validate.py` (`--validate-gate` enforces this in training).
- Production weights are only replaced by creating a new version and moving `current.json`; rollback is always possible.

## Road to V1

1. Run `gpu-mistral-qlora` training on a GPU machine.
2. Add a larger, properly licensed English/Tamil/Tanglish conversation dataset (thousands of multi-turn examples) via `datasets/pipeline.py`.
3. Evaluate against the base model on the independent test split and iterate on sampling and data quality.
4. Only then treat the resulting version as the V1 conversational model.

## Limitations

- The bundled smoke weights produce weak, repetitive output — expected at 40 steps on 45 examples; this is a pipeline demonstration, not a chat product.
- CPU training/inference is slow; use a GPU profile for anything beyond smoke tests.
- Tamil and Tanglish quality depends heavily on dataset coverage; the small base models are primarily English.
- Base model and dataset licenses remain applicable to fine-tuned weights; check each model card before commercial use.
