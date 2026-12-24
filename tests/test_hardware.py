from ortik.hardware import select_profile


def test_gpu_with_enough_memory_selects_mistral_qlora():
    gpu = {"available": True, "name": "A100", "memory_gb": 40.0}
    assert select_profile(gpu, 64.0, 16) == "gpu-mistral-qlora"


def test_small_gpu_selects_small_lora():
    gpu = {"available": True, "name": "GTX 1050", "memory_gb": 4.0}
    assert select_profile(gpu, 16.0, 8) == "gpu-small-lora"


def test_cpu_with_plenty_of_ram_selects_standard():
    gpu = {"available": False, "name": None, "memory_gb": 0.0}
    assert select_profile(gpu, 32.0, 8) == "cpu-standard"


def test_cpu_with_low_ram_selects_smoke():
    gpu = {"available": False, "name": None, "memory_gb": 0.0}
    assert select_profile(gpu, 6.0, 5) == "cpu-smoke"
    assert select_profile(gpu, None, 5) == "cpu-smoke"
