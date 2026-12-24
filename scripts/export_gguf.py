import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main():
    parser = argparse.ArgumentParser(description="Export a merged ORTIK AI model to GGUF via llama.cpp")
    parser.add_argument("--model", required=True, help="Merged model directory (contains config.json and weights)")
    parser.add_argument("--output", required=True, help="Output .gguf file path")
    parser.add_argument("--llama-cpp", default=None, help="Path to a local llama.cpp checkout (provides convert-hf-to-gguf.py)")
    parser.add_argument("--outtype", default="f16", help="GGUF quantization type, e.g. f16, q8_0, q4_0")
    args = parser.parse_args()

    model_dir = Path(args.model)
    if not (model_dir / "config.json").exists():
        sys.exit(f"Not a Hugging Face model directory: {model_dir}")

    if args.llama_cpp:
        converter = Path(args.llama_cpp) / "convert-hf-to-gguf.py"
    else:
        converter = None
    if converter is None or not converter.exists():
        sys.exit(
            "GGUF export needs the llama.cpp converter (convert-hf-to-gguf.py).\n"
            "Clone llama.cpp and pass --llama-cpp /path/to/llama.cpp, for example:\n"
            "  python3 scripts/export_gguf.py --model models/ortik-ai/v0.1-smoke/merged "
            "--output models/ortik-ai/v0.1-smoke/ortik.gguf --llama-cpp /path/to/llama.cpp --outtype q4_0"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, str(converter), str(model_dir), "--outfile", str(output), "--outtype", args.outtype],
        check=True,
    )
    print(f"GGUF model written to {output}")


if __name__ == "__main__":
    main()
