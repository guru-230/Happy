"""
GenesisAI Studio v2.0 Pro — Hardware Auto-Profiler
Detects CPU cores, RAM, PyTorch availability, and GPU (NVIDIA CUDA / Apple MPS)
to automatically pick the fastest backend and safest model preset.
"""

from __future__ import annotations

import os
import platform
from typing import Dict


def detect_hardware() -> Dict[str, object]:
    cpu_cores = os.cpu_count() or 2
    ram_gb = 0.0
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names:
            ram_gb = round(
                (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3), 1
            )
    except Exception:
        ram_gb = 0.0

    has_torch = False
    device = "cpu (numpy)"
    gpu_name = "None"
    vram_gb = 0.0

    try:
        import torch  # type: ignore

        has_torch = True
        if torch.cuda.is_available():
            device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
            gpu_name = "Apple Silicon GPU (MPS)"
        else:
            device = "cpu (pytorch)"
    except ImportError:
        pass

    if device in ("cuda", "mps"):
        recommended_preset = "pro_gpu" if vram_gb >= 6 or device == "mps" else "medium"
        recommended_backend = "pytorch"
    elif has_torch:
        recommended_preset = "starter"
        recommended_backend = "pytorch"
    else:
        recommended_preset = "starter"
        recommended_backend = "numpy"

    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
        "has_torch": has_torch,
        "device": device,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "recommended_backend": recommended_backend,
        "recommended_preset": recommended_preset,
    }
