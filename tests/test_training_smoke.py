import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(not os.environ.get("ORTIK_SLOW_TESTS"), reason="Set ORTIK_SLOW_TESTS=1 to run the end-to-end training smoke test")
def test_end_to_end_training_smoke(tmp_path):
    dataset_dir = tmp_path / "processed"
    subprocess.run(
        [sys.executable, "datasets/pipeline.py", "--input", "datasets/raw/sample_conversations.jsonl", "--output", str(dataset_dir)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    models_root = tmp_path / "models"
    result = subprocess.run(
        [
            sys.executable,
            "training/train.py",
            "--config", "cpu-smoke",
            "--dataset", str(dataset_dir),
            "--output", str(models_root),
            "--max-steps", "2",
            "--version-name", "test-v1",
            "--validate-gate",
            "--merge",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    version_dir = models_root / "ortik-ai" / "test-v1"
    assert (version_dir / "adapter" / "adapter_config.json").exists()
    assert (version_dir / "merged" / "model.safetensors").exists() or list((version_dir / "merged").glob("*.safetensors"))
    record = json.loads((version_dir / "version.json").read_text())
    assert record["base_model"] == "facebook/opt-125m"
    current = json.loads((models_root / "ortik-ai" / "current.json").read_text())
    assert current["current"] == "test-v1"
