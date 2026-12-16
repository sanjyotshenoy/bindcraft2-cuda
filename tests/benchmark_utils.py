"""Small, CPU-only helpers for benchmark reporting."""
from __future__ import annotations

import math


def memory_mib(value: str) -> float | None:
    """Parse nvidia-smi memory fields; unified-memory GPUs may report N/A."""
    try:
        number = float(value.strip())
    except ValueError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def format_gib(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.2f} GiB"
