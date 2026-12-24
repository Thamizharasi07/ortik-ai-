import json
import time
from pathlib import Path


def versions_dir(models_root):
    return Path(models_root) / "ortik-ai"


def _root(models_root):
    root = versions_dir(models_root)
    root.mkdir(parents=True, exist_ok=True)
    return root


def register_version(models_root, name, base_model, metadata=None):
    root = _root(models_root)
    version_dir = root / name
    version_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "name": name,
        "base_model": base_model,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "metadata": metadata or {},
    }
    (version_dir / "version.json").write_text(json.dumps(record, indent=2))
    return record


def list_versions(models_root):
    root = versions_dir(models_root)
    if not root.exists():
        return []
    records = []
    for version_dir in sorted(root.iterdir()):
        record_file = version_dir / "version.json"
        if record_file.exists():
            records.append(json.loads(record_file.read_text()))
    return sorted(records, key=lambda r: (r["created"], r["name"]))


def set_current(models_root, name):
    root = _root(models_root)
    if not (root / name / "version.json").exists():
        raise FileNotFoundError(f"Unknown version '{name}'")
    (root / "current.json").write_text(json.dumps({"current": name}, indent=2))


def get_current(models_root):
    current_file = versions_dir(models_root) / "current.json"
    if not current_file.exists():
        return None
    return json.loads(current_file.read_text()).get("current")


def resolve_version(models_root, name=None):
    if name in (None, "current"):
        name = get_current(models_root)
    if name is None:
        raise ValueError("No model version selected and no current version set")
    version_dir = versions_dir(models_root) / name
    if not version_dir.exists():
        raise FileNotFoundError(f"Version directory not found: {version_dir}")
    return version_dir


def rollback(models_root, steps=1):
    versions = list_versions(models_root)
    names = [v["name"] for v in versions]
    current = get_current(models_root)
    if current not in names:
        raise ValueError(f"Current version '{current}' is not in the version list")
    index = names.index(current) - steps
    if index < 0:
        raise ValueError("Cannot rollback further: no earlier version exists")
    set_current(models_root, names[index])
    return names[index]
