from ortik.conversation import (
    ASSISTANT_PREFIX,
    build_prompt_ids,
    build_prompt_text,
    build_training_example,
)


class CharTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) for ch in text]}


def messages():
    return [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]


def test_build_training_example_masks_non_assistant_tokens():
    example = build_training_example(messages(), "base-model", CharTokenizer(), max_length=512)
    assert example is not None
    labels = example["labels"]
    assert -100 in labels
    assistant_ids = [ord(ch) for ch in f"{ASSISTANT_PREFIX}Hi there\n"]
    assert all(token in labels for token in assistant_ids if token != -100)
    assert len(example["input_ids"]) == len(labels)


def test_build_training_example_truncates_from_the_left():
    example = build_training_example(messages(), "base-model", CharTokenizer(), max_length=20)
    assert len(example["input_ids"]) == 20
    assert any(label != -100 for label in example["labels"])


def test_build_training_example_returns_none_without_assistant_segment():
    only_user = [{"role": "user", "content": "Hello"}]
    assert build_training_example(only_user, "base-model", CharTokenizer(), 512) is None


def test_build_prompt_text_ends_with_assistant_prefix():
    text = build_prompt_text(messages()[:1], "base-model")
    assert text.endswith(ASSISTANT_PREFIX)
    assert "You are ORTIK AI" in text
    assert "base-model" in text


def test_build_prompt_ids_respects_max_length_and_keeps_recent_context():
    history = messages() + [{"role": "user", "content": "Follow up question"}]
    ids = build_prompt_ids(history, "base-model", CharTokenizer(), max_length=30)
    assert len(ids) == 30
    full = build_prompt_ids(history, "base-model", CharTokenizer(), max_length=4096)
    assert ids == full[-30:]
    tail = bytes(full[-7:]).decode()
    assert tail == ASSISTANT_PREFIX
