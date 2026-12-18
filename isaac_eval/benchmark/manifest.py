# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Benchmark manifest loaded from a phase bundle."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SCHEMA_SCENES = "tabletop/1"
"""Scene files are ``scenes/<task_id>-<scene_id>.json`` and name their ``scene_id``. Used when a bundle names none."""
SCHEMA_TASKS = "tabletop/2"
"""Task files are ``tasks/<task_id>.json`` (tabletop-bench-gen). A task's ``layout`` is its scene id."""
SCHEMAS = (SCHEMA_SCENES, SCHEMA_TASKS)


@dataclass
class Variant:
    """One pose distribution inside a scene."""

    name: str
    pose_jitter_m: float = 0.0


@dataclass
class SceneRequest:
    """A composed scene, or a count of seeds of one composer."""

    composer: str
    count: int = 1
    scene_id: str | None = None


@dataclass
class SuccessSpec:
    """Success block stored as the benchmark wrote it. The task package interprets it."""

    body: dict[str, Any]

    @property
    def kind(self) -> str:
        if "kind" in self.body:
            return str(self.body["kind"])
        return str(self.body.get("op", ""))

    @property
    def side(self) -> str:
        return str(self.body.get("side", "left"))

    @property
    def roles(self) -> dict[str, Any]:
        raw = self.body.get("roles") or {}
        return {str(role): name for role, name in raw.items()}


@dataclass
class TaskRequest:
    """One authored task, or a composed family when ``scenes`` is a count."""

    task_id: str
    scenes: list[SceneRequest]
    variants: list[Variant]
    instruction_pool: str
    instruction: str = ""
    success: SuccessSpec | None = None


@dataclass
class BenchmarkManifest:
    """Hidden phase benchmark. The shard size is pinned and does not follow GPU count."""

    version: str
    shard_size: int
    seed_salt: str
    tasks: list[TaskRequest] = field(default_factory=list)
    pack_by: str = "none"
    """``none`` builds one environment per (task, scene, variant). ``assets`` runs every task that
    builds the same Isaac stage in one environment, up to ``shard_size`` episodes at a time.
    ``background`` runs every task with the same background in one environment, whatever its
    surface and objects, in balanced shards of at most ``shard_size`` episodes."""
    bundle_dir: Path | None = None
    """Directory that holds ``benchmark.yaml`` and the scene files. Set by :func:`load_manifest`."""
    schema: str = SCHEMA_SCENES
    """Where the bundle keeps its scene files: the ``schema`` of ``manifest.yaml`` (see :func:`bundle_schema`)."""


PACK_MODES = ("none", "assets", "background")


def load_manifest(path: str | Path) -> BenchmarkManifest:
    """Load ``benchmark.yaml``."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return manifest_from_dict(data, bundle_dir=path.parent)


def bundle_schema(bundle_dir: str | Path | None) -> str:
    """Return the ``schema`` that the bundle's ``manifest.yaml`` declares.

    No bundle directory, no manifest, or a manifest without the key means ``tabletop/1``, the layout of
    ``franka-tabletop-v0`` and ``-v1``. Keep in step with ``franka_tabletop.scenes.layout``.

    Raises:
        ValueError: The manifest names a schema this evaluator does not know.
    """
    if bundle_dir is None:
        return SCHEMA_SCENES
    path = Path(bundle_dir) / "manifest.yaml"
    if not path.is_file():
        return SCHEMA_SCENES
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    schema = data.get("schema") if isinstance(data, dict) else None
    if schema is None:
        return SCHEMA_SCENES
    if str(schema) not in SCHEMAS:
        raise ValueError(f"{path} declares schema {schema!r}; known: {', '.join(SCHEMAS)}")
    return str(schema)


def scene_file(bundle_dir: str | Path, task_id: str, scene_id: str, schema: str | None = None) -> Path:
    """Path of the file that describes one scene under the bundle's ``schema``. The file may not exist."""
    schema = schema or bundle_schema(bundle_dir)
    if schema == SCHEMA_TASKS:
        return Path(bundle_dir) / "tasks" / f"{task_id}.json"
    return Path(bundle_dir) / "scenes" / f"{task_id}-{scene_id}.json"


def manifest_from_dict(data: dict[str, Any], bundle_dir: str | Path | None = None) -> BenchmarkManifest:
    """Build a manifest from a parsed mapping."""
    schema = bundle_schema(bundle_dir)
    tasks = [_task(item, None if bundle_dir is None else Path(bundle_dir), schema) for item in data["tasks"]]
    manifest = BenchmarkManifest(
        version=str(data["version"]),
        shard_size=int(data["shard_size"]),
        seed_salt=str(data["seed_salt"]),
        tasks=tasks,
        pack_by=str(data.get("pack_by", "none")),
        bundle_dir=None if bundle_dir is None else Path(bundle_dir),
        schema=schema,
    )
    if manifest.shard_size < 1:
        raise ValueError("shard_size must be >= 1")
    if manifest.pack_by not in PACK_MODES:
        raise ValueError(f"pack_by must be one of {PACK_MODES}, got {manifest.pack_by!r}")
    return manifest


def _task(item: dict[str, Any], bundle_dir: Path | None, schema: str = SCHEMA_SCENES) -> TaskRequest:
    instruction = str(item.get("instruction", ""))
    if "scene" in item:
        scene_id = str(item["scene"])
        scenes = [SceneRequest(composer=scene_id, count=1, scene_id=scene_id)]
        if "success" not in item:
            raise ValueError(f"task {item.get('task_id')} is missing success")
        if not instruction:
            raise ValueError(f"task {item.get('task_id')} is missing instruction")
    elif "scenes" not in item:
        if schema == SCHEMA_TASKS:
            scene_id, instruction = _task_binding(bundle_dir, item)
        else:
            scene_id, instruction = _scene_binding(bundle_dir, str(item["task_id"]))
        scenes = [SceneRequest(composer=scene_id, count=1, scene_id=scene_id)]
    else:
        scenes = []
        for scene in item["scenes"]:
            if isinstance(scene, str):
                scenes.append(SceneRequest(composer=scene, count=1, scene_id=scene))
            else:
                scenes.append(
                    SceneRequest(
                        composer=str(scene["composer"]),
                        count=int(scene.get("count", 1)),
                        scene_id=scene.get("scene_id"),
                    )
                )
    raw_variants = item.get("variants")
    if raw_variants:
        variants = [
            Variant(name=str(variant["name"]), pose_jitter_m=float(variant.get("pose_jitter_m", 0.0)))
            for variant in raw_variants
        ]
    else:
        variants = [Variant(name="nominal")]
    success = _success(item.get("success"))
    return TaskRequest(
        task_id=str(item["task_id"]),
        scenes=scenes,
        variants=variants,
        instruction_pool=str(item.get("instruction_pool", "")),
        instruction=instruction,
        success=success,
    )


def _scene_binding(bundle_dir: Path | None, task_id: str) -> tuple[str, str]:
    """Return ``(scene_id, instruction)`` from the one scene file for ``task_id``.

    A benchmark entry that names only ``task_id`` keeps its scene, instruction, and success
    check in ``scenes/<task_id>-<scene_id>.json``.

    Raises:
        ValueError: The bundle is unknown, the scene file is missing or duplicated, or it
            omits ``scene_id`` or ``instruction``.
    """
    if bundle_dir is None:
        raise ValueError(f"task {task_id} names no scene, and the bundle directory is unknown")
    matches = sorted((bundle_dir / "scenes").glob(f"{task_id}-*.json"))
    if len(matches) != 1:
        raise ValueError(
            f"task {task_id} needs one scene file under {bundle_dir / 'scenes'}, found {len(matches)}"
        )
    payload = json.loads(matches[0].read_text(encoding="utf-8"))
    scene_id = payload.get("scene_id")
    instruction = payload.get("instruction")
    if str(payload.get("task_id", "")) != task_id:
        raise ValueError(f"{matches[0].name} belongs to task {payload.get('task_id')!r}, not {task_id!r}")
    if not isinstance(scene_id, str) or not scene_id:
        raise ValueError(f"{matches[0].name} is missing scene_id")
    if matches[0].name != f"{task_id}-{scene_id}.json":
        raise ValueError(f"{matches[0].name} does not match scene_id {scene_id!r}")
    if not isinstance(instruction, str) or not instruction:
        raise ValueError(f"{matches[0].name} is missing instruction")
    return scene_id, instruction


def _task_binding(bundle_dir: Path | None, item: dict[str, Any]) -> tuple[str, str]:
    """Return ``(scene_id, instruction)`` from ``tasks/<task_id>.json`` of a ``tabletop/2`` bundle.

    The scene id is the task's ``layout``. ``layout`` and ``background`` in the ``benchmark.yaml`` row, when
    given, must equal the task file's.

    Raises:
        ValueError: The bundle is unknown, the task file is missing, or it disagrees with its row or omits
            ``layout`` or ``instruction``.
    """
    task_id = str(item["task_id"])
    if bundle_dir is None:
        raise ValueError(f"task {task_id} names no scene, and the bundle directory is unknown")
    path = bundle_dir / "tasks" / f"{task_id}.json"
    if not path.is_file():
        raise ValueError(f"task {task_id} needs {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} is not a JSON object")
    if str(payload.get("task_id", task_id)) != task_id:
        raise ValueError(f"{path.name} belongs to task {payload.get('task_id')!r}, not {task_id!r}")
    layout = payload.get("layout")
    instruction = payload.get("instruction")
    if not isinstance(layout, str) or not layout:
        raise ValueError(f"{path.name} is missing layout")
    for key in ("layout", "background"):
        if key in item and str(item[key]) != str(payload.get(key)):
            raise ValueError(f"{path.name} has {key} {payload.get(key)!r}, but benchmark.yaml says {item[key]!r}")
    if not isinstance(instruction, str) or not instruction:
        raise ValueError(f"{path.name} is missing instruction")
    return layout, instruction


def _success(block: dict[str, Any] | None) -> SuccessSpec | None:
    if block is None:
        return None
    if not isinstance(block, dict) or not block:
        raise ValueError("success must be a mapping")
    return SuccessSpec(body=dict(block))
