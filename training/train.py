import argparse
import json
import sys
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.utils.data import Dataset

from ortik import modelio
from ortik.config import resolve_profile
from ortik.conversation import build_training_example


class ConversationDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def collate_batch(batch, pad_token_id):
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids, labels, attention_mask = [], [], []
    for item in batch:
        ids = list(item["input_ids"])
        pads = max_len - len(ids)
        input_ids.append(ids + [pad_token_id] * pads)
        labels.append(list(item["labels"]) + [-100] * pads)
        attention_mask.append([1] * len(ids) + [0] * pads)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attention_mask),
    }


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def unique_version_name(models_root, base):
    root = modelio.versions_dir(models_root)
    name = base
    counter = 2
    while (root / name).exists():
        name = f"{base}-{counter}"
        counter += 1
    return name


def latest_checkpoint(checkpoints_dir):
    checkpoints = sorted(Path(checkpoints_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    return str(checkpoints[-1]) if checkpoints else None


def main():
    parser = argparse.ArgumentParser(description="ORTIK AI LoRA/QLoRA training pipeline")
    parser.add_argument("--config", default=None, help="Profile name from config/profiles (default: auto-detect hardware)")
    parser.add_argument("--dataset", default=str(REPO_ROOT / "datasets" / "processed"))
    parser.add_argument("--output", default=str(REPO_ROOT / "models"), help="Models root directory")
    parser.add_argument("--version-name", default="v0.1")
    parser.add_argument("--resume-from", default=None, help="Checkpoint path or 'latest'")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--base-model", default=None, help="Override profile base model")
    parser.add_argument("--validate-gate", action="store_true", help="Refuse to train unless the dataset passes validation")
    parser.add_argument("--merge", action="store_true", help="Also export a merged full-precision model")
    args = parser.parse_args()

    from ortik.dataset_validate import validate_dataset

    profile = resolve_profile(args.config)
    models_root = Path(args.output)
    base_model_name = args.base_model or profile["base_model"]
    max_steps = args.max_steps or profile["max_steps"]

    if args.validate_gate:
        report = validate_dataset(args.dataset)
        if not report["passed"]:
            print(json.dumps(report, indent=2))
            sys.exit("Dataset validation failed; refusing to train. Run datasets/validate.py to inspect.")

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    precision = profile["precision"] if use_cuda else "fp32"
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]

    quantization_config = None
    if profile.get("quantization") == "4bit":
        if not use_cuda:
            sys.exit("QLoRA 4-bit requires a CUDA GPU. Select a CPU profile instead.")
        try:
            from transformers import BitsAndBytesConfig
            from peft import prepare_model_for_kbit_training
        except ImportError:
            sys.exit("QLoRA requires bitsandbytes (GPU only). Install it and retry.")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
        )
    else:
        prepare_model_for_kbit_training = None

    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model

    cache_dir = str(models_root / "base")
    tokenizer = AutoTokenizer.from_pretrained(profile["tokenizer"], cache_dir=cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset_dir = Path(args.dataset)
    splits = {name: read_jsonl(dataset_dir / f"{name}.jsonl") for name in ("train", "validation", "test")}

    encoded = {}
    for name, examples in splits.items():
        encoded[name] = [
            item
            for item in (
                build_training_example(e["messages"], base_model_name, tokenizer, profile["max_length"])
                for e in examples
            )
            if item is not None
        ]
    if not encoded["train"]:
        sys.exit("No usable training examples after tokenization.")
    print(f"Encoded examples: { {name: len(items) for name, items in encoded.items()} }")

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        dtype=dtype,
        quantization_config=quantization_config,
        cache_dir=cache_dir,
    )
    if prepare_model_for_kbit_training is not None:
        model = prepare_model_for_kbit_training(model)

    lora = profile["lora"]
    lora_config = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"],
        task_type="CAUSAL_LM",
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    version_name = unique_version_name(models_root, args.version_name)
    checkpoints_dir = REPO_ROOT / "checkpoints" / version_name

    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        per_device_train_batch_size=profile["per_device_train_batch_size"],
        gradient_accumulation_steps=profile["gradient_accumulation_steps"],
        max_steps=max_steps,
        learning_rate=profile["learning_rate"],
        warmup_steps=max(1, int(max_steps * profile["warmup_ratio"])),
        weight_decay=profile["weight_decay"],
        logging_steps=5,
        eval_strategy="steps" if encoded["validation"] else "no",
        eval_steps=profile["eval"]["eval_steps"],
        save_strategy="steps",
        save_steps=profile["eval"]["save_steps"],
        save_total_limit=3,
        fp16=precision == "fp16",
        bf16=precision == "bf16",
        report_to=[],
        dataloader_num_workers=0,
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ConversationDataset(encoded["train"]),
        eval_dataset=ConversationDataset(encoded["validation"]) if encoded["validation"] else None,
        data_collator=partial(collate_batch, pad_token_id=tokenizer.pad_token_id),
        processing_class=tokenizer,
    )

    resume_from = args.resume_from
    if resume_from == "latest":
        resume_from = latest_checkpoint(checkpoints_dir)
        if resume_from is None:
            sys.exit(f"No checkpoints found in {checkpoints_dir}")
    train_result = trainer.train(resume_from_checkpoint=resume_from)
    eval_metrics = trainer.evaluate() if encoded["validation"] else {}

    version_dir = modelio.versions_dir(models_root) / version_name
    adapter_dir = version_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    merged = False
    if args.merge:
        merged_model = model.merge_and_unload()
        merged_dir = version_dir / "merged"
        merged_model.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        tokenizer.save_pretrained(REPO_ROOT / "tokenizer" / version_name)
        merged = True

    metadata = {
        "profile": profile["name"],
        "max_steps": max_steps,
        "train_loss": train_result.metrics.get("train_loss"),
        "eval_loss": eval_metrics.get("eval_loss"),
        "dataset": str(dataset_dir),
        "merged_export": merged,
        "hardware": profile["hardware"],
    }
    modelio.register_version(models_root, version_name, base_model_name, metadata)
    modelio.set_current(models_root, version_name)

    summary = {"version": version_name, "base_model": base_model_name, "device": device, **metadata}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
