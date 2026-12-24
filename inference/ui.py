import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def create_app(engine):
    import gradio as gr

    def respond(message, history):
        history = list(history or [])
        if not message.strip():
            yield history
            return
        chunks = []
        for chunk in engine.chat(message, stream=True):
            chunks.append(chunk)
            yield history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": "".join(chunks)},
            ]
        if not chunks:
            yield history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": ""},
            ]

    def clear():
        engine.reset()
        return []

    with gr.Blocks(title="ORTIK AI") as app:
        gr.Markdown(
            "# ORTIK AI\n"
            "Chat with your locally fine-tuned conversational model. "
            "Runs entirely on your machine, no external AI APIs."
        )
        chatbot = gr.Chatbot(height=420)
        with gr.Row():
            message = gr.Textbox(label="You", placeholder="Type a message...", scale=4)
            send = gr.Button("Send", scale=1)
            clear_button = gr.Button("Clear", scale=1)
        message.submit(respond, [message, chatbot], chatbot)
        send.click(respond, [message, chatbot], chatbot)
        clear_button.click(clear, None, chatbot)
    return app


def main():
    parser = argparse.ArgumentParser(description="ORTIK AI local web UI (Gradio)")
    parser.add_argument("--version", default="current", help="Model version name or 'current'")
    parser.add_argument("--models-root", default=str(REPO_ROOT / "models"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    from inference.engine import ConversationEngine

    models_root = Path(args.models_root)
    if args.version in (None, "current"):
        engine = ConversationEngine(models_root=models_root)
    else:
        candidate = models_root / "ortik-ai" / args.version
        engine = ConversationEngine(
            model_path=candidate if candidate.exists() else args.version,
            models_root=models_root,
        )

    app = create_app(engine)
    print(f"ORTIK AI web UI on http://{args.host}:{args.port} (local only, public sharing disabled)")
    app.launch(server_name=args.host, server_port=args.port, share=False)


if __name__ == "__main__":
    main()
