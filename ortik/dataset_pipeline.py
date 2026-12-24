import argparse
import csv
import json
from pathlib import Path

from ortik.text import (
    conversation_text,
    dedup_examples,
    detect_language,
    is_valid_example,
    normalize_example,
    split_examples,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_json(path):
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = data.get("examples") or data.get("conversations") or []
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of examples")
    return data


def load_jsonl(path):
    examples = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            examples.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {error}")
    return examples


def load_csv(path):
    examples = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("messages"):
                examples.append(json.loads(row["messages"]))
                continue
            if row.get("user") and row.get("assistant"):
                example = {
                    "messages": [
                        {"role": "user", "content": row["user"]},
                        {"role": "assistant", "content": row["assistant"]},
                    ]
                }
                if row.get("id"):
                    example["id"] = row["id"]
                if row.get("language"):
                    example["language"] = row["language"]
                examples.append(example)
    return examples


def load_examples(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        return load_json(path)
    if suffix in (".jsonl", ".ndjson"):
        return load_jsonl(path)
    if suffix == ".csv":
        return load_csv(path)
    raise ValueError(f"Unsupported dataset format: {path.suffix}")


def process_examples(raw_examples, val_ratio=0.1, test_ratio=0.1, seed=42):
    report = {"raw": len(raw_examples), "invalid_removed": 0, "duplicates_removed": 0}
    valid = []
    for example in raw_examples:
        if not is_valid_example(example):
            report["invalid_removed"] += 1
            continue
        valid.append(normalize_example(example))
    valid, removed = dedup_examples(valid)
    report["duplicates_removed"] = removed
    for example in valid:
        example["language"] = detect_language(conversation_text(example))
    train, validation, test = split_examples(valid, val_ratio, test_ratio, seed)
    report["final"] = len(valid)
    report["split"] = {"train": len(train), "validation": len(validation), "test": len(test)}
    languages = {}
    for example in valid:
        languages[example["language"]] = languages.get(example["language"], 0) + 1
    report["languages"] = languages
    return {"train": train, "validation": validation, "test": test}, report


def write_jsonl(path, examples):
    with open(path, "w") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="ORTIK AI dataset preparation pipeline")
    parser.add_argument("--input", action="append", required=True, help="Raw dataset file (JSON, JSONL or CSV); repeatable")
    parser.add_argument("--output", default=str(REPO_ROOT / "datasets" / "processed"))
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_examples = []
    for input_path in args.input:
        raw_examples.extend(load_examples(input_path))
    splits, report = process_examples(raw_examples, args.val_ratio, args.test_ratio, args.seed)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, examples in splits.items():
        write_jsonl(output_dir / f"{name}.jsonl", examples)
    report["seed"] = args.seed
    report["val_ratio"] = args.val_ratio
    report["test_ratio"] = args.test_ratio
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
