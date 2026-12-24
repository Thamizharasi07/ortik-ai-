#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if ! python3 -c "import torch" 2>/dev/null; then
  pip3 install torch --index-url https://download.pytorch.org/whl/cpu
fi
pip3 install -r requirements.txt

python3 datasets/pipeline.py --input datasets/raw/sample_conversations.jsonl
python3 datasets/validate.py --min-train 10
python3 -m pytest tests/ -q

echo "Setup complete. Next: python3 training/train.py --validate-gate --merge"
