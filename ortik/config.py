from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = REPO_ROOT / "config" / "profiles"


def load_profile(name):
    path = PROFILES_DIR / f"{name}.yaml"
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in PROFILES_DIR.glob("*.yaml")))
        raise FileNotFoundError(f"Unknown profile '{name}'. Available profiles: {available}")
    with open(path) as handle:
        profile = yaml.safe_load(handle)
    profile["name"] = path.stem
    return profile


def resolve_profile(requested=None):
    from ortik.hardware import cpu_count, gpu_info, select_profile, total_ram_gb

    hardware = {"gpu": gpu_info(), "ram_gb": total_ram_gb(), "cpus": cpu_count()}
    name = requested or select_profile(hardware["gpu"], hardware["ram_gb"], hardware["cpus"])
    profile = load_profile(name)
    profile["hardware"] = hardware
    return profile
