from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional

import psutil

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore


@dataclass
class HardwareInfo:
    device: str  # "cuda" or "cpu"
    gpu_name: Optional[str]
    vram_bytes: Optional[int]
    ram_bytes: int
    compute_type: str  # "float16" on GPU, "int8" on CPU by default


MODEL_VRAM_REQ = {
    "tiny": 1.0,
    "base": 1.0,
    "small": 2.0,
    "medium": 5.0,
    "large": 10.0,
    "large-v2": 10.0,
    "large-v3": 12.0,
}

CPU_RAM_REQ = {
    "tiny": 2.0,
    "base": 2.0,
    "small": 4.0,
    "medium": 8.0,
    "large": 16.0,
    "large-v2": 16.0,
    "large-v3": 20.0,
}


def _bytes_to_gb(b: Optional[int]) -> Optional[float]:
    if b is None:
        return None
    return b / (1024 ** 3)


def detect_hardware() -> HardwareInfo:
    ram_bytes = psutil.virtual_memory().total

    if torch is not None and torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        vram = props.total_memory
        gpu_name = props.name
        compute_type = "float16"
        return HardwareInfo(
            device="cuda",
            gpu_name=gpu_name,
            vram_bytes=vram,
            ram_bytes=ram_bytes,
            compute_type=compute_type,
        )
    else:
        return HardwareInfo(
            device="cpu",
            gpu_name=None,
            vram_bytes=None,
            ram_bytes=ram_bytes,
            compute_type="int8",
        )


def recommend_model(hw: HardwareInfo) -> str:
    # If user pins model via env, we will use that elsewhere; this is purely advisory
    if hw.device == "cuda":
        vram_gb = _bytes_to_gb(hw.vram_bytes) or 0
        # choose the largest model that fits available VRAM
        order = [
            "large-v3",
            "large-v2",
            "large",
            "medium",
            "small",
            "base",
            "tiny",
        ]
        for m in order:
            if vram_gb >= MODEL_VRAM_REQ[m]:
                return m
        return "base"
    else:
        ram_gb = _bytes_to_gb(hw.ram_bytes) or 0
        order = [
            "large-v3",
            "large-v2",
            "large",
            "medium",
            "small",
            "base",
            "tiny",
        ]
        for m in order:
            if ram_gb >= CPU_RAM_REQ[m]:
                return m
        return "base"


def validate_memory_for_model(hw: HardwareInfo, model_name: str) -> tuple[bool, str]:
    if hw.device == "cuda":
        vram_gb = _bytes_to_gb(hw.vram_bytes) or 0
        need = MODEL_VRAM_REQ.get(model_name, 2.0)
        ok = vram_gb >= need
        msg = f"GPU VRAM {vram_gb:.1f} GB; requires ~{need:.1f} GB"
        return ok, msg
    else:
        ram_gb = _bytes_to_gb(hw.ram_bytes) or 0
        need = CPU_RAM_REQ.get(model_name, 4.0)
        ok = ram_gb >= need
        msg = f"System RAM {ram_gb:.1f} GB; requires ~{need:.1f} GB"
        return ok, msg


def estimate_processing_time(duration_s: float, model_name: str, hw: HardwareInfo) -> float:
    # Rough real-time factor (RTF): smaller is faster
    # These are heuristic ballparks.
    if hw.device == "cuda":
        rtf_map = {
            "tiny": 0.02,
            "base": 0.03,
            "small": 0.05,
            "medium": 0.1,
            "large": 0.15,
            "large-v2": 0.15,
            "large-v3": 0.18,
        }
    else:
        rtf_map = {
            "tiny": 0.3,
            "base": 0.5,
            "small": 0.8,
            "medium": 1.5,
            "large": 3.0,
            "large-v2": 3.2,
            "large-v3": 3.5,
        }
    rtf = rtf_map.get(model_name, 1.0)
    return duration_s * rtf

