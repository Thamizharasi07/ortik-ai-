USER_PREFIX = "User: "
ASSISTANT_PREFIX = "Ortik: "


def system_prompt(base_model):
    return (
        "You are ORTIK AI, a friendly conversational assistant.\n"
        f"You are a small language model fine-tuned from {base_model}.\n"
        "You run locally on the user's device without external AI APIs.\n"
    )


def format_messages(messages, base_model):
    parts = [system_prompt(base_model)]
    for message in messages:
        prefix = USER_PREFIX if message["role"] == "user" else ASSISTANT_PREFIX
        parts.append(f"{prefix}{message['content']}\n")
    return "".join(parts)


def build_training_example(messages, base_model, tokenizer, max_length):
    segments = [(system_prompt(base_model), False)]
    for message in messages:
        if message["role"] == "user":
            segments.append((f"{USER_PREFIX}{message['content']}\n", False))
        else:
            segments.append((f"{ASSISTANT_PREFIX}{message['content']}\n", True))
    input_ids = []
    labels = []
    for text, train_on_it in segments:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        input_ids.extend(ids)
        labels.extend(ids if train_on_it else [-100] * len(ids))
    input_ids = input_ids[-max_length:]
    labels = labels[-max_length:]
    if not any(label != -100 for label in labels):
        return None
    return {"input_ids": input_ids, "labels": labels}


def build_prompt_text(history, base_model):
    text = format_messages(history, base_model)
    if not text.endswith(ASSISTANT_PREFIX):
        text += ASSISTANT_PREFIX
    return text


def build_prompt_ids(history, base_model, tokenizer, max_length):
    text = build_prompt_text(history, base_model)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return ids[-max_length:]
