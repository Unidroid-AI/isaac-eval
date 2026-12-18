# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bundle schemas: ``tabletop/1`` (``scenes/``) plans exactly as before, ``tabletop/2`` (``tasks/``) is read too."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from isaac_eval.benchmark.expand import expand, make_shards
from isaac_eval.benchmark.manifest import (
    SCHEMA_SCENES,
    SCHEMA_TASKS,
    bundle_schema,
    load_manifest,
    manifest_from_dict,
    scene_file,
)
from isaac_eval.benchmark.packing import pack_key_for, scene_background

SOURCE = Path(__file__).resolve().parents[2]

# Plans of the bundles a live challenge uses, recorded with the code from before schemas existed. A change
# here changes job ids, seeds or shards of that challenge: never update these to make a test pass.
FROZEN_PLANS = {
    "franka-tabletop-v0": (60, 4, "07eaf06ae3b9c8a31b77a9d4d74c9bc820e03934028e906a461aa84759ea0460"),
    "franka-tabletop-v1": (60, 4, "040746f23c04658e18b3b20b3c9d33d6a3c91061dd78b29a35de88928ecb3100"),
    "franka-tabletop-v0-v1": (120, 8, "ec67020c1d73ce65d21aaf1edfe12a77990148d8e07cd5854dad0305c8ab9ae9"),
}


def _envhub_bundle(name: str) -> Path | None:
    for root in (SOURCE, SOURCE.parent):
        path = root / "envhub" / "environments" / name
        if (path / "benchmark.yaml").is_file():
            return path
    return None


def plan_digest(manifest) -> tuple[int, int, str]:
    """``(jobs, shards, sha256)`` of everything the evaluator decides before Isaac starts."""
    jobs = expand(manifest, episodes=1)
    shards = make_shards(jobs, manifest.shard_size, pack_key_for(manifest), mixed=manifest.pack_by == "background")
    plan = {
        "version": manifest.version,
        "shard_size": manifest.shard_size,
        "seed_salt": manifest.seed_salt,
        "pack_by": manifest.pack_by,
        "jobs": [[j.job_id, j.task_id, j.scene_id, j.variant, j.seed, j.instruction] for j in jobs],
        "shards": [[s.pack, s.variant, s.mixed, [j.job_id for j in s.jobs]] for s in shards],
    }
    text = json.dumps(plan, sort_keys=True, separators=(",", ":"))
    return len(jobs), len(shards), hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("name", sorted(FROZEN_PLANS))
def test_frozen_bundles_plan_exactly_as_before(name):
    root = _envhub_bundle(name)
    if root is None:
        pytest.skip(f"{name} is not checked out")
    manifest = load_manifest(root / "benchmark.yaml")
    assert manifest.schema == SCHEMA_SCENES
    assert plan_digest(manifest) == FROZEN_PLANS[name]


# ---------------------------------------------------------------- tabletop/2


def _task_file(task_id: str, layout: str, background: str, instruction: str = "do it") -> dict:
    return {
        "task_id": task_id,
        "layout": layout,
        "background": background,
        "surface": "oak",
        "instruction": instruction,
        "success": {"op": "picked_up", "object": "a"},
        "placements": [{"slot": "a", "name": "a", "kind": "item", "usd": "assets/a.usd"}],
    }


def _tabletop2(tmp_path: Path, tasks: list[dict], header: dict | None = None, schema: str = SCHEMA_TASKS) -> Path:
    (tmp_path / "manifest.yaml").write_text(
        yaml.safe_dump({"id": "tbg-test", "format": "isaac-eval", "schema": schema}), encoding="utf-8"
    )
    (tmp_path / "tasks").mkdir()
    for task in tasks:
        (tmp_path / "tasks" / f"{task['task_id']}.json").write_text(json.dumps(task), encoding="utf-8")
    rows = [{"task_id": t["task_id"], "layout": t["layout"], "background": t["background"]} for t in tasks]
    data = {"version": "tbg-test", "shard_size": 2, "seed_salt": "s", "pack_by": "background", **(header or {})}
    (tmp_path / "benchmark.yaml").write_text(yaml.safe_dump({**data, "tasks": rows}, sort_keys=False), encoding="utf-8")
    return tmp_path


def test_a_bundle_without_schema_is_tabletop_1(tmp_path):
    assert bundle_schema(None) == SCHEMA_SCENES
    assert bundle_schema(tmp_path) == SCHEMA_SCENES
    (tmp_path / "manifest.yaml").write_text("id: x\n", encoding="utf-8")
    assert bundle_schema(tmp_path) == SCHEMA_SCENES
    assert scene_file(tmp_path, "t", "s") == tmp_path / "scenes" / "t-s.json"


def test_an_unknown_schema_is_refused(tmp_path):
    (tmp_path / "manifest.yaml").write_text("id: x\nschema: tabletop/9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tabletop/9"):
        bundle_schema(tmp_path)


def test_tabletop_2_takes_scene_and_instruction_from_the_task_file(tmp_path):
    tasks = [
        _task_file("00000001__pick_a", "s000000_00003", "hall", "Pick up a."),
        _task_file("00000002__pick_b", "s000000_00001", "hall", "Pick up b."),
        _task_file("00000003__pick_c", "s000000_00003", "studio", "Pick up c."),
    ]
    manifest = load_manifest(_tabletop2(tmp_path, tasks) / "benchmark.yaml")
    assert manifest.schema == SCHEMA_TASKS
    assert [(t.task_id, t.scenes[0].scene_id, t.instruction) for t in manifest.tasks] == [
        ("00000001__pick_a", "s000000_00003", "Pick up a."),
        ("00000002__pick_b", "s000000_00001", "Pick up b."),
        ("00000003__pick_c", "s000000_00003", "Pick up c."),
    ]
    assert scene_file(tmp_path, "00000001__pick_a", "s000000_00003") == tmp_path / "tasks" / "00000001__pick_a.json"
    assert scene_background(tmp_path, "00000003__pick_c", "s000000_00003") == "studio"
    jobs = expand(manifest)
    shards = make_shards(jobs, manifest.shard_size, pack_key_for(manifest), mixed=True)
    assert sorted(len(shard.jobs) for shard in shards) == [1, 2]
    assert {shard.pack.split("#")[0] for shard in shards} == {"hall", "studio"}


@pytest.mark.parametrize("key, value", [("layout", "s000000_99999"), ("background", "elsewhere")])
def test_tabletop_2_refuses_a_row_that_disagrees_with_its_task_file(tmp_path, key, value):
    _tabletop2(tmp_path, [_task_file("00000001__pick_a", "s000000_00003", "hall")])
    data = yaml.safe_load((tmp_path / "benchmark.yaml").read_text(encoding="utf-8"))
    data["tasks"][0][key] = value
    with pytest.raises(ValueError, match=key):
        manifest_from_dict(data, bundle_dir=tmp_path)


def test_tabletop_2_needs_the_task_file_its_layout_and_instruction(tmp_path):
    _tabletop2(tmp_path, [_task_file("00000001__pick_a", "s000000_00003", "hall")])
    header = {"version": "v", "shard_size": 1, "seed_salt": "s"}
    with pytest.raises(ValueError, match="00000002__missing"):
        manifest_from_dict({**header, "tasks": [{"task_id": "00000002__missing"}]}, bundle_dir=tmp_path)
    for key in ("layout", "instruction"):
        payload = _task_file("00000001__pick_a", "s000000_00003", "hall")
        del payload[key]
        (tmp_path / "tasks" / "00000001__pick_a.json").write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match=f"missing {key}"):
            manifest_from_dict({**header, "tasks": [{"task_id": "00000001__pick_a"}]}, bundle_dir=tmp_path)


@pytest.mark.parametrize("name", ["franka-tabletop-v2", "franka-tabletop-v3"])
def test_real_tabletop_bench_gen_bundles_plan_as_tabletop_2(name):
    root = _envhub_bundle(name)
    if root is None or bundle_schema(root) != SCHEMA_TASKS:
        pytest.skip(f"{name} is not checked out, or its headers predate tbg upgrade")
    index = yaml.safe_load((root / "benchmark.yaml").read_text(encoding="utf-8"))
    manifest = load_manifest(root / "benchmark.yaml")
    assert manifest.version == name
    jobs = expand(manifest, episodes=1)
    shards = make_shards(jobs, manifest.shard_size, pack_key_for(manifest), mixed=manifest.pack_by == "background")
    assert len(jobs) == len(index["tasks"]) == 60
    assert [job.scene_id for job in jobs] == [row["layout"] for row in index["tasks"]]
    assert all(job.instruction for job in jobs)
    assert {shard.pack.split("#")[0] for shard in shards} == {row["background"] for row in index["tasks"]}
    assert all(len(shard.jobs) <= manifest.shard_size for shard in shards)
