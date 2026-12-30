"""The device's wait and the host that a timing ran on, for stage D's speed runner
(`multi_speed`; stage B's `model_speed` is archived, 2026-11-16).

Design: frontend.md §3 (D136); multi_control.md §6.1 (D181).
"""

from __future__ import annotations

import os
from typing import Any, Callable

import torch


def synchroniser(device: torch.device) -> Callable[[], None]:
    """The device's wait: the GPU's synchronisation, nothing on the CPU."""
    if device.type == "cuda":
        return lambda: torch.cuda.synchronize(device)
    return lambda: None


def host_info(device: torch.device) -> dict[str, Any]:
    """What the setting ran on, as information (never judged)."""
    out = {"device": str(device), "torch": torch.__version__, "threads": torch.get_num_threads(),
           "loadAverage": list(os.getloadavg()), "cpus": os.cpu_count()}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        out.update(name=torch.cuda.get_device_name(device), freeMemoryBytes=int(free), totalMemoryBytes=int(total))
    return out
