import hashlib
import random
import re
import unicodedata

TANGLISH_LEXICON = {
    "enna", "eppadi", "sari", "appa", "amma", "romba", "irukku",
    "irukken", "ippadi", "avlo", "ennaku", "vanakkam",
}

ROLES = ("user", "assistant")


def normalize_whitespace(text):
    return re.sub(r"[ \t]+", " ", text).strip()


def clean_text(text):
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(
        ch for ch in text if ch in "\n\t" or unicodedata.category(ch) != "Cc"
    )
    lines = [normalize_whitespace(line) for line in text.split("\n")]
    return "\n".join(lines).strip()


def conversation_text(example):
    return "\n".join(f"{m['role']}: {m['content']}" for m in example["messages"])


def example_key(example):
    text = conversation_text(example)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def is_valid_example(example):
    if not isinstance(example, dict):
        return False
    messages = example.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return False
    if len(messages) % 2 != 0:
        return False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            return False
        expected_role = ROLES[index % 2]
        if message.get("role") != expected_role:
            return False
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            return False
    return True


def normalize_example(example):
    messages = [
        {"role": m["role"], "content": clean_text(m["content"])}
        for m in example["messages"]
    ]
    normalized = {"messages": messages}
    if example.get("id") is not None:
        normalized["id"] = str(example["id"])
    if example.get("language"):
        normalized["language"] = example["language"]
    return normalized


def dedup_examples(examples):
    seen = set()
    kept = []
    removed = 0
    for example in examples:
        key = example_key(example)
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        kept.append(example)
    return kept, removed


def detect_language(text):
    if any(0x0B80 <= ord(ch) <= 0x0BFF for ch in text):
        return "ta"
    words = set(re.findall(r"[a-z]+", text.lower()))
    if words & TANGLISH_LEXICON:
        return "ta-en"
    return "en"


def split_examples(examples, val_ratio=0.1, test_ratio=0.1, seed=42):
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be >= 0 and sum to < 1")
    items = list(examples)
    random.Random(seed).shuffle(items)
    total = len(items)
    n_test = int(total * test_ratio)
    n_val = int(total * val_ratio)
    test = items[:n_test]
    validation = items[n_test:n_test + n_val]
    train = items[n_test + n_val:]
    return train, validation, test
