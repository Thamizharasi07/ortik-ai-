import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch

from inference.engine import ConversationEngine
from ortik import modelio
from ortik.conversation import format_messages


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def perplexity(engine, examples, max_length=128):
    losses = []
    model = engine.model
    tokenizer = engine.tokenizer
    device = engine.device
    with torch.no_grad():
        for example in examples:
            text = format_messages(example["messages"], engine.base_model_name)
            ids = tokenizer(text, add_special_tokens=False)["input_ids"][-max_length:]
            if len(ids) < 8:
                continue
            inputs = torch.tensor([ids], dtype=torch.long).to(device)
            outputs = model(input_ids=inputs, labels=inputs)
            losses.append(outputs.loss.item())
    if not losses:
        return None
    mean_loss = sum(losses) / len(losses)
    return {"mean_loss": mean_loss, "perplexity": math.exp(mean_loss), "examples": len(losses)}


def text_metrics(responses):
    if not responses:
        return {}
    total_words = 0
    unique_words = 0
    repeated_trigrams = 0
    total_trigrams = 0
    for response in responses:
        words = response.lower().split()
        total_words += len(words)
        unique_words += len(set(words))
        trigrams = list(zip(words, words[1:], words[2:]))
        counts = Counter(trigrams)
        repeated_trigrams += sum(count - 1 for count in counts.values() if count > 1)
        total_trigrams += len(trigrams)
    return {
        "responses": len(responses),
        "avg_words": round(total_words / len(responses), 2),
        "distinct_1": round(unique_words / total_words, 4) if total_words else None,
        "repeated_trigram_ratio": round(repeated_trigrams / total_trigrams, 4) if total_trigrams else 0.0,
        "empty": sum(1 for r in responses if not r.strip()),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare a fine-tuned ORTIK AI version against its base model")
    parser.add_argument("--version", default="current")
    parser.add_argument("--models-root", default=str(REPO_ROOT / "models"))
    parser.add_argument("--dataset", default=str(REPO_ROOT / "datasets" / "processed"))
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "evaluation" / "results"))
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    args = parser.parse_args()

    models_root = Path(args.models_root)
    version_dir = modelio.resolve_version(models_root, args.version)
    record = json.loads((version_dir / "version.json").read_text())
    base_model_name = record["base_model"]

    candidate = ConversationEngine(model_path=version_dir, models_root=models_root)
    candidate.sampling["max_new_tokens"] = args.max_new_tokens
    base = ConversationEngine(base_model=base_model_name, models_root=models_root)
    base.sampling["max_new_tokens"] = args.max_new_tokens

    test_examples = read_jsonl(Path(args.dataset) / "test.jsonl")
    report = {
        "version": record["name"],
        "base_model": base_model_name,
        "perplexity": {
            "base": perplexity(base, test_examples),
            "candidate": perplexity(candidate, test_examples),
        },
        "generations": [],
        "metrics": {},
    }

    base_responses, candidate_responses = [], []
    for example in test_examples[: args.samples]:
        prompt = next(m["content"] for m in example["messages"] if m["role"] == "user")
        base.reset()
        candidate.reset()
        base_response = base.chat(prompt)
        candidate_response = candidate.chat(prompt)
        base_responses.append(base_response)
        candidate_responses.append(candidate_response)
        report["generations"].append(
            {"prompt": prompt, "base": base_response, "candidate": candidate_response}
        )

    report["metrics"] = {"base": text_metrics(base_responses), "candidate": text_metrics(candidate_responses)}

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{record['name']}.json"
    output_file.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nReport written to {output_file}")


if __name__ == "__main__":
    main()
