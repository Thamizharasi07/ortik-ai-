from inference.engine import ConversationEngine


class CharTokenizer:
    pad_token = "<pad>"
    eos_token = "<eos>"
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) for ch in text]}


def make_engine():
    engine = ConversationEngine.__new__(ConversationEngine)
    engine.history = []
    engine.base_model_name = "base-model"
    engine.tokenizer = CharTokenizer()
    engine.max_length = 512
    engine.sampling = {"max_new_tokens": 8}
    engine._generate = lambda prompt_ids, streamer=None: "generated response"
    return engine


def test_chat_appends_user_and_assistant_to_history():
    engine = make_engine()
    response = engine.chat("Hello")
    assert response == "generated response"
    assert engine.history == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "generated response"},
    ]


def test_chat_uses_previous_turns_as_context():
    engine = make_engine()
    engine.chat("First question")
    engine.chat("Follow up")
    assert [m["content"] for m in engine.history if m["role"] == "user"] == ["First question", "Follow up"]


def test_reset_clears_history():
    engine = make_engine()
    engine.chat("Hello")
    engine.reset()
    assert engine.history == []
