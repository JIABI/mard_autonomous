"""Device + dtype selection.

The whole point of Phase A is that the *oracle interface* (consistent-set +
witness search over 1e3-1e4 candidate `z`) is the bottleneck, not the ML models.
We put that search on the GPU by keeping the forward model as batched tensor ops.

Priority: CUDA (the A100 target) > MPS (Apple-Silicon dev box) > CPU.
Note: MPS does not support float64, so dtype is device-aware.
"""
from __future__ import annotations

import torch


def select_device(prefer: str = "auto") -> torch.device:
    prefer = (prefer or "auto").lower()
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device.prefer='cuda' but CUDA is not available")
        return torch.device("cuda")
    if prefer == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("device.prefer='mps' but MPS is not available")
        return torch.device("mps")
    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_dtype(device: torch.device, want_float64: bool = True) -> torch.dtype:
    """float64 where supported (CUDA/CPU); float32 on MPS which lacks float64."""
    if device.type == "mps":
        return torch.float32
    return torch.float64 if want_float64 else torch.float32


def device_report(device: torch.device) -> dict:
    info = {"type": device.type}
    if device.type == "cuda":
        idx = device.index or 0
        info["name"] = torch.cuda.get_device_name(idx)
        props = torch.cuda.get_device_properties(idx)
        info["total_memory_gb"] = round(props.total_memory / 1e9, 2)
        info["multi_processor_count"] = props.multi_processor_count
    elif device.type == "mps":
        info["name"] = "Apple MPS"
    else:
        info["name"] = "CPU"
    return info
