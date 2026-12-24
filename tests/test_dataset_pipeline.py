import json

from ortik.dataset_pipeline import load_examples, process_examples, write_jsonl
from ortik.dataset_validate import validate_dataset
from ortik.text import example_key


def example(identifier, user, assistant):
    return {"id": identifier, "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]}


def test_load_examples_supports_json_jsonl_and_csv(tmp_path):
    json_file = tmp_path / "data.json"
    json_file.write_text(json.dumps([example("1", "hi", "hello")]))
    jsonl_file = tmp_path / "data.jsonl"
    jsonl_file.write_text(json.dumps(example("2", "hi", "hello")) + "\n")
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("id,user,assistant\n3,hello,hi there\n")

    assert len(load_examples(json_file)) == 1
    assert len(load_examples(jsonl_file)) == 1
    loaded_csv = load_examples(csv_file)
    assert loaded_csv[0]["messages"][0]["content"] == "hello"


def test_process_examples_cleans_filters_dedups_and_splits():
    raw = [example(str(i), f"question {i}", f"answer {i}") for i in range(20)]
    raw.append(example("dup", "question 0", "answer 0"))
    raw.append({"messages": [{"role": "user", "content": "missing assistant"}]})
    raw.append({"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": "x"}]})

    splits, report = process_examples(raw, val_ratio=0.2, test_ratio=0.2, seed=3)
    assert report["raw"] == 23
    assert report["invalid_removed"] == 2
    assert report["duplicates_removed"] == 1
    assert report["final"] == 20
    assert report["split"] == {"train": 12, "validation": 4, "test": 4}
    assert all("language" in e for e in splits["train"])


def test_validate_dataset_passes_on_clean_processed_dir(tmp_path):
    raw = [example(str(i), f"question {i}", f"answer {i}") for i in range(30)]
    splits, _ = process_examples(raw, 0.1, 0.1, seed=1)
    for name, examples in splits.items():
        write_jsonl(tmp_path / f"{name}.jsonl", examples)

    report = validate_dataset(tmp_path, min_train_examples=10)
    assert report["passed"] is True
    assert report["counts"]["train"] == 24


def test_validate_dataset_fails_on_missing_files_and_small_train(tmp_path):
    report = validate_dataset(tmp_path, min_train_examples=10)
    assert report["passed"] is False
    assert report["checks"]["train_exists"]["passed"] is False

    raw = [example(str(i), f"q{i}", f"a{i}") for i in range(4)]
    splits, _ = process_examples(raw, 0.25, 0.25, seed=1)
    for name, examples in splits.items():
        write_jsonl(tmp_path / f"{name}.jsonl", examples)
    report = validate_dataset(tmp_path, min_train_examples=10)
    assert report["passed"] is False
    assert report["checks"]["min_train_examples"]["passed"] is False


def test_validate_dataset_detects_cross_split_duplicates(tmp_path):
    dupe = example("x", "same question", "same answer")
    for name in ("train", "validation", "test"):
        examples = [example(f"{name}-1", f"q{name}", f"a{name}")] if name != "train" else [dupe, example("t2", "q2", "a2")]
        if name == "validation":
            examples = [dupe]
        write_jsonl(tmp_path / f"{name}.jsonl", examples)
    report = validate_dataset(tmp_path, min_train_examples=1)
    assert report["passed"] is False
    assert report["checks"]["no_duplicates"]["passed"] is False
