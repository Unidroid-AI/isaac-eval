# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Process that evaluates one env-scene combination of a checkpoint run.

The process is spawned, never forked: a process forked after Isaac Sim started cannot use the GPU. It starts its own
simulator, and the parent runs without one. Nothing here may import torch or Isaac Lab before the simulator is up.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from typing import Any


def run_env_scene(
    config_dict: dict[str, Any],
    env_scene_combo: dict[str, Any],
    checkpoint_path: str | None,
    output_path: str,
    start_time: float,
    launcher_args: dict[str, Any] | None = None,
) -> None:
    """Evaluate one combination and write its episodes to ``output_path``. Never returns.

    The process always leaves through ``os._exit``: Isaac Sim's teardown can hang, or replace the exit code.

    Args:
        config_dict: Configuration dictionary.
        env_scene_combo: Environment-scene combination to evaluate.
        checkpoint_path: Optional path to policy checkpoint.
        output_path: Path to save episode results as JSON.
        start_time: Parent's start time, so ``timeout_seconds`` covers the whole campaign.
        launcher_args: ``AppLauncher`` arguments. Headless when omitted.
    """
    exit_code = 1
    try:
        _evaluate(config_dict, env_scene_combo, checkpoint_path, output_path, start_time, launcher_args)
        exit_code = 0
    except KeyboardInterrupt:
        exit_code = 130
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)


def _evaluate(config_dict, env_scene_combo, checkpoint_path, output_path, start_time, launcher_args) -> None:
    from ..utils.launch import simulator
    from ..utils.stack import describe_stack

    args = dict(launcher_args) if launcher_args is not None else {"headless": True}
    evaluator = None

    def make_cfg():
        nonlocal evaluator
        from ..domain.config import EvalConfig
        from .evaluator import IsaacLabEvaluator

        config = EvalConfig(**{**config_dict, "env_scenes": [env_scene_combo]})
        evaluator = IsaacLabEvaluator(config, checkpoint_path=checkpoint_path, subprocess_mode=True)
        return evaluator.env_manager.prepare_env_cfg(env_scene_combo["env_id"], env_scene_combo["scene"])

    with simulator(make_cfg, args, cameras=bool(config_dict.get("enable_cameras"))) as cfg:
        evaluator.stacks = [describe_stack(cfg)]
        _campaign(evaluator, output_path, start_time)


def _campaign(evaluator, output_path, start_time) -> None:
    evaluator.start_time = start_time
    # The evaluator persists results before env.close(), so that a native crash inside close()
    # (e.g. IsaacLab reward_manager destructor stack overflow) does not discard the episode data.
    evaluator._subprocess_output_path = output_path
    episodes = evaluator.run_campaign(policy=None)
    # Fallback write, for a campaign that returned instead of exiting after its own write.
    with open(output_path, "w", encoding="utf-8", errors="replace") as f:
        json.dump([e.to_dict() for e in episodes], f, ensure_ascii=False)
