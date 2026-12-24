import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from inference.engine import ConversationEngine
from ortik.config import resolve_profile


def main():
    parser = argparse.ArgumentParser(description="ORTIK AI terminal chat")
    parser.add_argument("--version", default="current", help="Model version name, 'current', or a version directory")
    parser.add_argument("--models-root", default=str(REPO_ROOT / "models"))
    parser.add_argument("--config", default=None, help="Sampling defaults from a config profile")
    parser.add_argument("--demo", default=None, help="Single user message, non-interactive")
    parser.add_argument("--log", action="store_true", help="Log conversations to logs/conversations.jsonl (never used for training)")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--no-stream", action="store_true")
    args = parser.parse_args()

    sampling = {}
    if args.config:
        sampling = resolve_profile(args.config).get("inference", {})
    for key, value in (
        ("temperature", args.temperature),
        ("top_p", args.top_p),
        ("max_new_tokens", args.max_new_tokens),
    ):
        if value is not None:
            sampling[key] = value

    models_root = Path(args.models_root)
    version_path = args.version
    if version_path in (None, "current"):
        engine = ConversationEngine(models_root=models_root, sampling=sampling)
    else:
        candidate = models_root / "ortik-ai" / version_path
        engine = ConversationEngine(model_path=candidate if candidate.exists() else version_path, models_root=models_root, sampling=sampling)

    version_label = getattr(engine, "base_model_name", None)
    print(f"ORTIK AI chat (base: {version_label}, device: {engine.device}). /help for commands.")

    log_path = REPO_ROOT / "logs" / "conversations.jsonl"

    def log_turn(user_text, response):
        if not args.log:
            return
        log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user": user_text,
            "assistant": response,
        }
        with open(log_path, "a") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def ask(user_text):
        if args.no_stream or args.demo is not None:
            response = engine.chat(user_text)
            print(f"Ortik: {response}")
        else:
            print("Ortik: ", end="", flush=True)
            chunks = []
            for chunk in engine.chat(user_text, stream=True):
                chunks.append(chunk)
                print(chunk, end="", flush=True)
            response = "".join(chunks)
            print()
        log_turn(user_text, response)

    if args.demo is not None:
        ask(args.demo)
        return

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text in ("/quit", "/exit"):
            break
        if user_text == "/reset":
            engine.reset()
            print("Conversation reset.")
            continue
        if user_text == "/help":
            print("Commands: /reset (clear context), /quit (exit)")
            continue
        ask(user_text)


if __name__ == "__main__":
    main()
