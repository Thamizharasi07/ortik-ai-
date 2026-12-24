import os


def cpu_count():
    return os.cpu_count() or 1


def total_ram_gb():
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024 * 1024), 1)
    except OSError:
        pass
    return None


def gpu_info():
    try:
        import torch
    except ImportError:
        return {"available": False, "name": None, "memory_gb": 0.0}
    if not torch.cuda.is_available():
        return {"available": False, "name": None, "memory_gb": 0.0}
    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "memory_gb": round(props.total_memory / (1024 ** 3), 1),
    }


def select_profile(gpu, ram_gb, cpus):
    if gpu.get("available") and gpu.get("memory_gb", 0) >= 20:
        return "gpu-mistral-qlora"
    if gpu.get("available"):
        return "gpu-small-lora"
    if ram_gb is not None and ram_gb >= 16 and cpus >= 4:
        return "cpu-standard"
    return "cpu-smoke"
