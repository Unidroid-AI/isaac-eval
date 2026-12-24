# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""What produced a score: simulator version, GPU, driver, and what the task says about its physics and rules.

Scores are only comparable within one stack, so each result names it. A field that cannot be read is left out.
"""

from __future__ import annotations

import importlib.metadata
from typing import Any

_PACKAGES = {"isaaclab": "isaaclab", "newton": "newton", "mujoco_warp": "mujoco-warp", "warp": "warp-lang", "ovrtx": "ovrtx"}


def describe_stack(cfg: Any = None) -> dict[str, str]:
    """The stack of this process. A task adds its own entries with a ``run_info`` mapping on its env config."""
    stack = {}
    for name, package in _PACKAGES.items():
        try:
            stack[name] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    stack.update(_gpu(str(getattr(getattr(cfg, "sim", None), "device", None) or "cuda:0")))
    info = getattr(cfg, "run_info", None)
    if isinstance(info, dict):
        stack.update({str(key): str(value) for key, value in info.items()})
    return stack


def distinct_stacks(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The different stacks among ``records``, first seen first. More than one means the episodes ran on unlike GPUs."""
    stacks: list[dict[str, str]] = []
    for record in records:
        stack = record.get("stack")
        if stack and stack not in stacks:
            stacks.append(stack)
    return stacks


def _gpu(device: str) -> dict[str, str]:
    """Name and driver of the simulation device. Empty on a CPU device or without a driver."""
    if not device.startswith("cuda"):
        return {}
    try:
        import torch

        found = {"gpu": torch.cuda.get_device_name(device)}
    except (ImportError, RuntimeError, AssertionError, ValueError):
        return {}
    try:
        with open("/proc/driver/nvidia/version", encoding="utf-8") as file:
            words = file.readline().split()
        found["driver"] = next(word for word in words if word[:1].isdigit() and "." in word)
    except (OSError, StopIteration):
        pass
    return found
