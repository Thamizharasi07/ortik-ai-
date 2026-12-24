from ortik.text import (
    clean_text,
    conversation_text,
    dedup_examples,
    detect_language,
    is_valid_example,
    split_examples,
)


def make_example(user="Hello", assistant="Hi there"):
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]}


def test_clean_text_removes_control_chars_and_collapses_whitespace():
    assert clean_text("  hello\x00 world\t " ) == "hello world"
    assert clean_text("line1\r\nline2") == "line1\nline2"


def test_is_valid_example_accepts_alternating_roles():
    assert is_valid_example(make_example())
    multi = {
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": "d"},
        ]
    }
    assert is_valid_example(multi)


def test_is_valid_example_rejects_bad_shapes():
    assert not is_valid_example({"messages": [{"role": "user", "content": "hi"}]})
    assert not is_valid_example({"messages": [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "yo"}]})
    assert not is_valid_example({"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": "hi"}]})
    assert not is_valid_example({"messages": "not-a-list"})
    assert not is_valid_example({})


def test_dedup_examples_removes_exact_duplicates():
    first = make_example()
    second = make_example(user="Different", assistant="Response")
    kept, removed = dedup_examples([first, dict(first), second])
    assert removed == 1
    assert len(kept) == 2


def test_detect_language():
    assert detect_language("வணக்கம்") == "ta"
    assert detect_language("Enna eppadi irukeengal?") == "ta-en"
    assert detect_language("How are you today?") == "en"


def test_split_examples_is_deterministic_and_disjoint():
    examples = [make_example(user=f"q{i}", assistant=f"a{i}") for i in range(50)]
    train1, val1, test1 = split_examples(examples, 0.2, 0.2, seed=7)
    train2, val2, test2 = split_examples(examples, 0.2, 0.2, seed=7)
    assert (train1, val1, test1) == (train2, val2, test2)
    assert len(val1) == 10 and len(test1) == 10 and len(train1) == 30
    keys = [conversation_text(e) for e in train1 + val1 + test1]
    assert len(keys) == len(set(keys))


def test_split_examples_rejects_bad_ratios():
    import pytest

    with pytest.raises(ValueError):
        split_examples([make_example()], 0.5, 0.5)
