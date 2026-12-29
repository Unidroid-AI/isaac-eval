# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Seed the simulator process before each shard."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np


def repeatable_physics(cfg: Any) -> Any:
    """Ask the physics engine of an env config to repeat a run exactly on the same GPU. Returns ``cfg``.

    Isaac Lab 3.1 has one switch for all engines. An engine setting that the task made itself stays, and so does a
    config of Isaac Lab 3.0, which has no such switch. A task whose scenes are too large for exact repeats says so with
    ``exact_repeats = False`` on its config; its scores then vary a little from run to run.
    """
    physics = getattr(getattr(cfg, "sim", None), "physics", None)
    if getattr(cfg, "exact_repeats", True) and getattr(physics, "deterministic", None) is False:
        physics.deterministic = True
    return cfg


def apply_determinism(seed: int) -> None:
    """Seed Python, numpy, and torch, and request deterministic kernels."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
