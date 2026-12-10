# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-axis results: tag episodes with axes, then report success per axis level.

An *axis* is one way the episodes of a benchmark differ (``skill``, ``horizon``, ``clutter``, ``scene``,
``instruction``, ``layout``). A *level* is one value on it (``horizon: single``). Tags are informational:
they never change an episode, a seed, a ``job_id`` or the score.

Where tags come from:

* Generic tags that every benchmark has: ``layout`` from the variant (``nominal`` or ``jittered``) and
  ``instruction`` from one fixed wording (``canonical``) versus a pool (``paraphrased``).
* A task package may add more. It provides ``tags_for(bundle_dir, task_id, scene_id, variant) -> dict[str, str]``
  in ``<package>.axes`` (``<package>`` is the top-level package of ``task_module``), or anywhere else named by
  ``axes_entry`` in the eval config. It reads the bundle and must not import Isaac.

The report holds only aggregates (never task ids, scene ids or seeds):

* A level with fewer than ``min_episodes`` episodes is pooled into ``other``. A pool that is still too small
  is left out, and an axis that ends with fewer than two levels is left out.
* Each level has the episode count, successes, success rate, a Wilson 95% interval, and, when the scorer
  provides them, the mean episode score and mean progress.
"""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Callable, Mapping
from typing import Any

from .expand import Tagger
from .manifest import BenchmarkManifest, TaskRequest, Variant

AXES_VERSION = 1
CATALOG = ("skill", "horizon", "clutter", "scene", "instruction", "layout")
"""The axis keys the report accepts. Other keys from a task package are dropped."""

DEFAULT_MIN_EPISODES = 10
OTHER = "other"
HOOK_NAME = "tags_for"
_SLUG = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_Z95 = 1.959963984540054


def wilson_interval(successes: int, episodes: int, z: float = _Z95) -> tuple[float, float]:
    """Wilson score interval of a success rate. ``(0.0, 1.0)`` when there are no episodes."""
    if episodes <= 0:
        return 0.0, 1.0
    p = successes / episodes
    denominator = 1.0 + z * z / episodes
    centre = (p + z * z / (2.0 * episodes)) / denominator
    margin = z * math.sqrt(p * (1.0 - p) / episodes + z * z / (4.0 * episodes * episodes)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


# ---------------------------------------------------------------- tagging


def load_hook(task_module: str | None, axes_entry: str | None = None) -> Callable[..., Mapping[str, str]] | None:
    """The task package's ``tags_for``, or None when it has none.

    An explicit ``axes_entry`` must resolve. Without one, a missing ``<package>.axes`` module is not an error.
    """
    if axes_entry:
        module_name, _, attribute = axes_entry.partition(":")
        module = importlib.import_module(module_name)
        hook = getattr(module, attribute or HOOK_NAME)
        if not callable(hook):
            raise TypeError(f"axes_entry {axes_entry!r} is not callable")
        return hook
    if not task_module:
        return None
    module_name = f"{task_module.split('.')[0]}.axes"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name in (module_name, module_name.split(".")[0]):
            return None
        raise
    hook = getattr(module, HOOK_NAME, None)
    return hook if callable(hook) else None


def clean_tags(raw: Mapping[str, Any] | None) -> dict[str, str]:
    """Keep catalog axes whose level is a short lowercase slug."""
    tags: dict[str, str] = {}
    for axis, level in (raw or {}).items():
        if axis in CATALOG and isinstance(level, str) and _SLUG.match(level):
            tags[axis] = level
    return tags


def make_tagger(
    manifest: BenchmarkManifest,
    task_module: str | None = None,
    axes_entry: str | None = None,
    *,
    hook: Callable[..., Mapping[str, str]] | None = None,
    warn: Callable[[str], None] = lambda message: print(message, flush=True),
) -> Tagger:
    """Tagger for :func:`isaac_eval.benchmark.expand.expand`: generic tags first, then the task package's.

    A hook that raises never fails the evaluation. The episodes just carry the generic tags.
    """
    if hook is None:
        hook = load_hook(task_module, axes_entry)
    bundle_dir = manifest.bundle_dir
    cache: dict[tuple[str, str, str], dict[str, str]] = {}

    def tagger(task: TaskRequest, scene_id: str, variant: Variant) -> dict[str, str]:
        key = (task.task_id, scene_id, variant.name)
        if key in cache:
            return cache[key]
        tags = {
            "layout": "nominal" if variant.pose_jitter_m == 0 else "jittered",
            "instruction": "canonical" if task.instruction else "paraphrased",
        }
        if hook is not None:
            try:
                tags.update(clean_tags(hook(bundle_dir, task.task_id, scene_id, variant.name)))
            except Exception as exc:  # noqa: BLE001 - axes are informational and must never cost a score
                warn(f"[WARN] axes: {task.task_id}/{scene_id} not tagged by the task package: {exc}")
        cache[key] = tags
        return tags

    return tagger


# ---------------------------------------------------------------- aggregation


def _level_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    episodes = len(rows)
    successes = sum(1 for row in rows if row.get("success"))
    low, high = wilson_interval(successes, episodes)
    stats: dict[str, Any] = {
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes if episodes else 0.0,
        "ci_low": low,
        "ci_high": high,
    }
    for key, source in (("mean_score", "episode_score"), ("progress", "progress")):
        values = [float(row[source]) for row in rows if isinstance(row.get(source), (int, float))]
        if values:
            stats[key] = sum(values) / len(values)
    return stats


def aggregate_axes(
    rows: list[dict[str, Any]],
    tags_by_job: Mapping[str, Mapping[str, str]],
    *,
    min_episodes: int = DEFAULT_MIN_EPISODES,
) -> dict[str, Any] | None:
    """The ``axes`` block for scored episode ``rows`` (each with ``job_id``), or None when no axis is reportable.

    Rows whose job has no tag on an axis do not count for that axis. Rows are never dropped from ``overall``.
    """
    if not rows:
        return None
    min_episodes = max(1, int(min_episodes))
    by_axis: dict[str, dict[str, Any]] = {}
    for axis in CATALOG:
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            level = (tags_by_job.get(row.get("job_id")) or {}).get(axis)
            if level:
                groups.setdefault(level, []).append(row)
        kept: dict[str, list[dict[str, Any]]] = {}
        small: list[dict[str, Any]] = []
        for level, group in groups.items():
            if len(group) >= min_episodes:
                kept[level] = group
            else:
                small.extend(group)
        if small:
            pool = kept.get(OTHER, []) + small
            if len(pool) >= min_episodes:
                kept[OTHER] = pool
        if len(kept) < 2:
            continue
        by_axis[axis] = {level: _level_stats(kept[level]) for level in sorted(kept, key=lambda k: (k == OTHER, k))}
    if not by_axis:
        return None
    return {
        "version": AXES_VERSION,
        "min_episodes": min_episodes,
        "overall": _level_stats(rows),
        "by_axis": by_axis,
    }


def render_axes(block: Mapping[str, Any] | None) -> str:
    """A short text table of an ``axes`` block, for the console of a local run. Empty when there is none."""
    if not block:
        return ""
    overall = block["overall"]
    lines = [
        "Results by axis (informational, not part of the score):",
        f"  overall: {_cell(overall)}",
    ]
    for axis, levels in block["by_axis"].items():
        lines.append(f"  {axis}:")
        width = max(len(level) for level in levels)
        for level, stats in levels.items():
            lines.append(f"    {level.ljust(width)}  {_cell(stats)}")
    return "\n".join(lines)


def _cell(stats: Mapping[str, Any]) -> str:
    text = (
        f"{stats['success_rate']:.0%} success "
        f"[{stats['ci_low']:.0%}, {stats['ci_high']:.0%}] over {stats['episodes']} episodes"
    )
    if "mean_score" in stats:
        text += f", score {stats['mean_score']:.3f}"
    return text


def tags_by_job(jobs) -> dict[str, dict[str, str]]:
    """``job_id`` to tags for the jobs that have any."""
    return {job.job_id: dict(job.tags) for job in jobs if job.tags}


__all__ = [
    "AXES_VERSION",
    "CATALOG",
    "DEFAULT_MIN_EPISODES",
    "OTHER",
    "aggregate_axes",
    "clean_tags",
    "load_hook",
    "make_tagger",
    "render_axes",
    "tags_by_job",
    "wilson_interval",
]
