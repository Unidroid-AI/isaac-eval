# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Find the benchmark bundle of an evaluation on this machine. Nothing is downloaded.

A Unidroid validator downloads the bundle through BenchHub and mounts it read-only, for example at
``/benchmark/<benchmark_id>``. Everyone else gets it with ``udcli bench download <benchmark_id>``.
"""

from __future__ import annotations

import os

from udbench import Bundle, resolve
from udbench.cache import BUNDLE_DIR_ENV

EXIT_CONFIG_ERROR = 5
"""Exit code emitted when config or bundle resolution fails before any episode worker starts."""


def bundle_dir_arg(explicit: str | None) -> str | None:
    """``--bundle-dir``, else ``$ISAAC_EVAL_BUNDLE_DIR``, else None (look in the ``udcli`` cache)."""
    return explicit or os.environ.get(BUNDLE_DIR_ENV) or None


def find_bundle(explicit: str | None, env_id: str | None = None) -> Bundle:
    """The bundle in ``--bundle-dir`` / ``$ISAAC_EVAL_BUNDLE_DIR``, else ``env_id`` from the ``udcli`` cache.

    A folder that was given is used even when its manifest has another id than ``env_id``: BenchHub may list a
    bundle under another id. ``$ISAAC_EVAL_BUNDLE_DIR`` is set to it, so that task packages and worker processes
    find the same folder.

    Raises:
        FileNotFoundError: There is no bundle.
        ValueError: The bundle's manifest is invalid, or the cached bundle has another id.
    """
    folder = bundle_dir_arg(explicit)
    if folder is None:
        bundle = resolve(env_id)
    else:
        bundle = Bundle.open(folder)
        os.environ[BUNDLE_DIR_ENV] = str(bundle.path)
        if env_id and bundle.id != env_id:
            print(f"[INFO] benchmark {env_id} is served by bundle {bundle.id}", flush=True)
    print(f"[INFO] benchmark {bundle.id} read from {bundle.path}", flush=True)
    return bundle


__all__ = ["BUNDLE_DIR_ENV", "EXIT_CONFIG_ERROR", "bundle_dir_arg", "find_bundle"]
