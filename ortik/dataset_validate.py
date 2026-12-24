import argparse
import json
import sys
from pathlib import Path

from ortik.dataset_pipeline import load_examples
from ortik.text import example_key, is_valid_example

REPO_ROOT = Path(__file__).resolve().parent.parent


def validate_dataset(processed_dir, min_train_examples=10):
    processed_dir = Path(processed_dir)
    checks = {}

    def check(name, passed, detail=""):
        checks[name] = {"passed": bool(passed), "detail": detail}

    splits = {}
    for name in ("train", "validation", "test"):
        path = processed_dir / f"{name}.jsonl"
        if not path.exists():
            check(f"{name}_exists", False, f"missing {path}")
            splits[name] = []
            continue
        check(f"{name}_exists", True)
        splits[name] = load_examples(path)

    all_valid = all(is_valid_example(e) for examples in splits.values() for e in examples)
    check("all_examples_valid", all_valid)

    train_count = len(splits["train"])
    check("min_train_examples", train_count >= min_train_examples, f"train={train_count}, required>={min_train_examples}")

    keys = [example_key(e) for examples in splits.values() for e in examples]
    check("no_duplicates", len(keys) == len(set(keys)), f"{len(keys) - len(set(keys))} duplicate(s)")

    passed = all(item["passed"] for item in checks.values())
    return {
        "passed": passed,
        "counts": {name: len(examples) for name, examples in splits.items()},
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description="Validate a processed ORTIK AI dataset before retraining")
    parser.add_argument("--dataset", default=str(REPO_ROOT / "datasets" / "processed"))
    parser.add_argument("--min-train", type=int, default=10)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    report = validate_dataset(args.dataset, args.min_train)
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
