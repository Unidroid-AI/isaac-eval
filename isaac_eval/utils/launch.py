# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Start the simulator that the installed Isaac Lab needs.

Isaac Lab 3.0 starts Isaac Sim first, and only then can a task be imported. From 3.1 on the task's config comes first: it
names the physics engine and the renderer, and Isaac Sim starts only for a config that asks for it.

Nothing here may import torch or Isaac Lab when the module is loaded.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any


def app_comes_first() -> bool:
    """Whether Isaac Sim has to run before a task is imported. True up to Isaac Lab 3.0.

    Isaac Lab 3.1 moved its Isaac Sim launcher to a package of its own.
    """
    return importlib.util.find_spec("isaaclab_isaacsim") is None


def add_launcher_args(parser) -> None:
    """Add the launcher options (``--device`` and others) of the installed Isaac Lab to ``parser``."""
    if app_comes_first():
        from isaaclab.app import AppLauncher

        AppLauncher.add_app_launcher_args(parser)
    else:
        from isaaclab.app import add_launcher_args as add

        add(parser)


@contextmanager
def simulator(make_cfg: Callable[[], Any], launcher_args: dict[str, Any], cameras: bool = False) -> Iterator[Any]:
    """Run the block with a simulator that fits the config, and hand it that config.

    Args:
        make_cfg: Imports the task and builds the config of its first environment.
        launcher_args: Parsed launcher options.
        cameras: The task renders images. Isaac Lab 3.1 reads this from the config instead.
    """
    args = dict(launcher_args)
    if app_comes_first():
        from isaaclab.app import AppLauncher

        # Lab 3 dropped the --enable_cameras flag. The launcher still reads the attribute.
        if cameras:
            args["enable_cameras"] = True
        launcher = AppLauncher(args)
        yield make_cfg()
        # Not after an error: closing ends the process with exit code 0.
        launcher.app.close()
        return

    from isaaclab.app import launch_simulation

    cfg = make_cfg()
    if cfg is None:
        raise RuntimeError("Isaac Lab 3.1 needs the task's config to start a simulator, and this task has none")
    with launch_simulation(cfg, args):
        yield cfg
