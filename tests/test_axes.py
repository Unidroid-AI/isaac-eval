# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-axis results: tagging, aggregation, privacy folding, and the report files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from isaac_eval.benchmark import axes
from isaac_eval.benchmark.aggregate import score_records, write_outputs
from isaac_eval.benchmark.expand import expand
from isaac_eval.benchmark.manifest import manifest_from_dict
from isaac_eval.domain.config import EvalConfig


def _manifest(tasks: int = 4, jitter: bool = False) -> object:
    variants = [{"name": "nominal"}] + ([{"name": "wide", "pose_jitter_m": 0.05}] if jitter else [])
    return manifest_from_dict(
        {
            "version": "t-v0",
            "shard_size": 4,
            "seed_salt": "salt",
            "tasks": [
                {
                    "task_id": f"task_{index}",
                    "scene": f"scene_{index}",
                    "instruction": f"Do thing {index}",
                    "success": {"op": "in_container", "objects": ["a"], "container": "b"},
                    "variants": variants,
                }
                for index in range(tasks)
            ],
        }
    )


def _rows(plan: list[tuple[str, bool]]) -> tuple[list[dict], dict[str, dict[str, str]]]:
    """Rows and tags from (level of the ``horizon`` axis, success) pairs."""
    rows, tags = [], {}
    for index, (level, success) in enumerate(plan):
        job = f"job{index:03d}"
        rows.append({"job_id": job, "success": success, "progress": 1.0 if success else 0.25, "episode_score": 0.9 if success else 0.1})
        tags[job] = {"horizon": level}
    return rows, tags


# ---------------------------------------------------------------- statistics


def test_wilson_interval_matches_known_values():
    low, high = axes.wilson_interval(5, 10)
    assert abs(low - 0.2366) < 1e-3 and abs(high - 0.7634) < 1e-3
    assert axes.wilson_interval(0, 0) == (0.0, 1.0)
    low, high = axes.wilson_interval(0, 20)
    assert low == 0.0 and 0.1 < high < 0.2
    low, high = axes.wilson_interval(20, 20)
    assert high == 1.0 and 0.8 < low < 0.9


# ---------------------------------------------------------------- aggregation


def test_levels_report_counts_rate_interval_and_means():
    rows, tags = _rows([("single", True)] * 8 + [("single", False)] * 2 + [("multi", True)] * 3 + [("multi", False)] * 7)
    block = axes.aggregate_axes(rows, tags, min_episodes=10)
    assert block["version"] == axes.AXES_VERSION and block["min_episodes"] == 10
    assert block["overall"]["episodes"] == 20 and block["overall"]["successes"] == 11
    single = block["by_axis"]["horizon"]["single"]
    assert single["episodes"] == 10 and single["successes"] == 8 and single["success_rate"] == 0.8
    assert single["ci_low"] < 0.8 < single["ci_high"]
    assert abs(single["mean_score"] - (8 * 0.9 + 2 * 0.1) / 10) < 1e-9
    assert abs(single["progress"] - (8 * 1.0 + 2 * 0.25) / 10) < 1e-9
    assert list(block["by_axis"]["horizon"]) == ["multi", "single"]


def test_small_levels_pool_into_other():
    rows, tags = _rows(
        [("single", True)] * 12 + [("multi", False)] * 12 + [("odd_a", True)] * 4 + [("odd_b", False)] * 7
    )
    levels = axes.aggregate_axes(rows, tags, min_episodes=10)["by_axis"]["horizon"]
    assert set(levels) == {"single", "multi", "other"}
    assert levels["other"]["episodes"] == 11 and levels["other"]["successes"] == 4
    assert list(levels)[-1] == "other"


def test_a_pool_that_is_still_small_is_left_out():
    rows, tags = _rows([("single", True)] * 12 + [("multi", False)] * 12 + [("odd", True)] * 3)
    levels = axes.aggregate_axes(rows, tags, min_episodes=10)["by_axis"]["horizon"]
    assert set(levels) == {"single", "multi"}


def test_small_pool_joins_an_existing_other_level():
    rows, tags = _rows([("single", True)] * 12 + [("other", False)] * 11 + [("odd", True)] * 3)
    levels = axes.aggregate_axes(rows, tags, min_episodes=10)["by_axis"]["horizon"]
    assert levels["other"]["episodes"] == 14


def test_single_level_axes_are_omitted_and_empty_runs_have_no_block():
    rows, tags = _rows([("single", True)] * 30)
    assert axes.aggregate_axes(rows, tags, min_episodes=10) is None
    assert axes.aggregate_axes([], {}, min_episodes=10) is None
    rows, tags = _rows([("single", True)] * 12 + [("odd", True)] * 3)
    assert axes.aggregate_axes(rows, tags, min_episodes=10) is None


def test_rows_without_a_tag_count_only_in_overall():
    rows, tags = _rows([("single", True)] * 10 + [("multi", False)] * 10)
    rows.append({"job_id": "untagged", "success": True, "progress": 1.0})
    block = axes.aggregate_axes(rows, tags, min_episodes=10)
    assert block["overall"]["episodes"] == 21
    assert sum(level["episodes"] for level in block["by_axis"]["horizon"].values()) == 20


def test_aggregation_is_deterministic():
    rows, tags = _rows([("single", True), ("multi", False)] * 15)
    assert axes.aggregate_axes(rows, tags, min_episodes=5) == axes.aggregate_axes(list(rows), dict(tags), min_episodes=5)


def test_render_lists_every_level():
    rows, tags = _rows([("single", True)] * 10 + [("multi", False)] * 10)
    text = axes.render_axes(axes.aggregate_axes(rows, tags, min_episodes=10))
    assert "overall:" in text and "horizon:" in text and "single" in text and "multi" in text
    assert axes.render_axes(None) == ""


# ---------------------------------------------------------------- tagging


def test_generic_tags_follow_the_variant_and_the_instruction():
    manifest = _manifest(tasks=1, jitter=True)
    jobs = expand(manifest, 1, tagger=axes.make_tagger(manifest, hook=None))
    assert {job.variant: job.tags["layout"] for job in jobs} == {"nominal": "nominal", "wide": "jittered"}
    assert all(job.tags["instruction"] == "canonical" for job in jobs)


def test_tags_never_change_job_ids_seeds_or_order():
    manifest = _manifest(tasks=3, jitter=True)
    plain = expand(manifest, 2)
    tagged = expand(manifest, 2, tagger=axes.make_tagger(manifest, hook=lambda *a: {"skill": "container"}))
    assert [(j.job_id, j.seed, j.task_id, j.variant) for j in plain] == [
        (j.job_id, j.seed, j.task_id, j.variant) for j in tagged
    ]
    assert plain == tagged  # tags are not part of equality
    assert all(job.tags == {} for job in plain)


def test_task_package_tags_are_cleaned_and_win_over_generic_ones():
    manifest = _manifest(tasks=1)
    seen = []

    def hook(bundle_dir, task_id, scene_id, variant):
        seen.append((task_id, scene_id, variant))
        return {"skill": "container", "horizon": "Bad Level", "unknown_axis": "x", "scene": 3, "layout": "custom"}

    jobs = expand(manifest, 3, tagger=axes.make_tagger(manifest, hook=hook))
    assert seen == [("task_0", "scene_0", "nominal")], "the hook runs once per task, scene and variant"
    assert jobs[0].tags == {"layout": "custom", "instruction": "canonical", "skill": "container"}


def test_a_failing_task_package_never_fails_the_run():
    manifest = _manifest(tasks=2)
    warnings = []

    def hook(*args):
        raise RuntimeError("scene file is odd")

    jobs = expand(manifest, 1, tagger=axes.make_tagger(manifest, hook=hook, warn=warnings.append))
    assert len(warnings) == 2 and "scene file is odd" in warnings[0]
    assert all(job.tags == {"layout": "nominal", "instruction": "canonical"} for job in jobs)


def test_hook_is_found_by_convention_or_by_axes_entry(tmp_path: Path, monkeypatch):
    package = tmp_path / "fake_task_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "axes.py").write_text(
        "def tags_for(bundle_dir, task_id, scene_id, variant):\n    return {'skill': 'container'}\n"
        "def other(bundle_dir, task_id, scene_id, variant):\n    return {'skill': 'other'}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    assert axes.load_hook("fake_task_pkg.tasks")(None, "t", "s", "v") == {"skill": "container"}
    assert axes.load_hook("fake_task_pkg.tasks", "fake_task_pkg.axes:other")(None, "t", "s", "v") == {"skill": "other"}
    assert axes.load_hook("no_such_task_pkg.tasks") is None
    assert axes.load_hook(None) is None
    with pytest.raises(ImportError):
        axes.load_hook("fake_task_pkg.tasks", "no_such_task_pkg.axes:tags_for")


def test_a_task_package_without_axes_is_fine(tmp_path: Path, monkeypatch):
    package = tmp_path / "plain_task_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert axes.load_hook("plain_task_pkg.tasks") is None


# ---------------------------------------------------------------- the report


def _records(count: int) -> tuple[list[dict], dict[str, dict[str, str]]]:
    records, tags = [], {}
    for index in range(count):
        job = f"{index:04d}"
        success = index % 3 != 0
        records.append(
            {
                "job_id": job,
                "task_id": f"t{index % 5}",
                "scene_id": "s",
                "variant": "nominal",
                "episode_index": 0,
                "seed": index,
                "success": success,
                "failed": not success,
                "steps": 100,
                "timeout": not success,
                "completion_time_s": 6.0 if success else None,
                "sparc": -2.0 if success else None,
                "progress": 1.0 if success else 0.5,
                "trajectory_hash": "h",
            }
        )
        tags[job] = {"horizon": "single" if index % 2 else "multi", "scene": "lab"}
    return records, tags


def test_report_carries_axes_and_per_episode_tags_without_changing_the_score():
    records, tags = _records(40)
    plain_score, plain_metrics, plain_report = score_records(records, "manipulation.multitask", "v1", 500, max_episode_time_s=20.0)
    score, metrics, report = score_records(
        records, "manipulation.multitask", "v1", 500, max_episode_time_s=20.0, tags_by_job=tags, min_axis_episodes=10
    )
    assert score == plain_score and metrics == plain_metrics
    assert "axes" not in plain_report
    block = report["axes"]
    assert set(block["by_axis"]) == {"horizon"}, "the single-level scene axis is omitted"
    assert block["overall"]["episodes"] == 40
    assert sum(level["episodes"] for level in block["by_axis"]["horizon"].values()) == 40
    assert all(row["tags"]["horizon"] in ("single", "multi") for row in report["episodes"])
    assert all(row["episode_score"] is not None for row in report["episodes"])
    pooled = sum(row["episode_score"] for row in report["episodes"]) / 40
    assert abs(pooled - report["pooled_score"]) < 1e-9


def test_axes_reach_results_json_and_the_validator_file_but_not_the_public_summary(tmp_path: Path):
    records, tags = _records(40)
    score, metrics, report = score_records(
        records, "manipulation.multitask", "v1", 500, max_episode_time_s=20.0, tags_by_job=tags, min_axis_episodes=10
    )
    write_outputs(tmp_path, score, metrics, report=report, metadata={"runtime": "brain"})
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert results["report"]["axes"] == report["axes"]
    payload = json.loads((tmp_path / "evaluation_result.json").read_text(encoding="utf-8"))
    assert payload["metadata"]["axes"] == report["axes"]
    assert "episodes" not in payload["metadata"] and "tasks" not in payload and "task_rates" not in payload["metadata"]
    summary = (tmp_path / "summary.txt").read_text(encoding="utf-8")
    assert "horizon" not in summary and "axis" not in summary.lower(), "summary.txt is public before the reveal"
    assert "t0" not in json.dumps(payload["metadata"]["axes"]), "no task id in the aggregate"


def test_without_tags_the_outputs_are_as_before(tmp_path: Path):
    records, _ = _records(12)
    score, metrics, report = score_records(records, "manipulation.multitask", "v1", 500, max_episode_time_s=20.0)
    write_outputs(tmp_path, score, metrics, report=report, metadata={})
    payload = json.loads((tmp_path / "evaluation_result.json").read_text(encoding="utf-8"))
    assert "axes" not in payload["metadata"]
    assert all("tags" not in row for row in report["episodes"])


# ---------------------------------------------------------------- config


def test_config_accepts_and_checks_the_axes_keys(tmp_path: Path):
    base = {"task_name": "t", "task_type": "manipulation.multitask", "runtime": "brain", "category": "manipulation",
            "benchmark_env_id": "b", "brain": {"socket_dir": "/run/brain", "step_timeout_s": 1, "open_loop_horizon": 1}}
    config = EvalConfig(**base, axes_entry="pkg.axes:tags_for", min_axis_episodes=5)
    config.validate()
    assert config.to_dict()["axes_entry"] == "pkg.axes:tags_for" and config.to_dict()["min_axis_episodes"] == 5
    with pytest.raises(ValueError, match="min_axis_episodes"):
        EvalConfig(**base, min_axis_episodes=0).validate()
    with pytest.raises(ValueError, match="axes_entry"):
        EvalConfig(**base, axes_entry="a:b:c").validate()
    EvalConfig(**base).validate()

# ---------------------------------------------------------------- a real run


def test_example_run_reports_the_expected_levels():
    """60 episodes of a franka-tabletop run, tagged by franka_tabletop.axes from the v0 bundle's scene files."""
    data = json.loads((Path(__file__).parent / "fixtures" / "example_run_axes.json").read_text(encoding="utf-8"))
    rows = [{k: v for k, v in e.items() if k != "tags"} for e in data["episodes"]]
    tags = {e["job_id"]: e["tags"] for e in data["episodes"]}
    block = axes.aggregate_axes(rows, tags, min_episodes=10)
    counts = {a: {level: (s["episodes"], s["successes"]) for level, s in v.items()} for a, v in block["by_axis"].items()}
    assert counts == {
        "skill": {"container": (33, 18), "place_on": (17, 13), "other": (10, 4)},
        "horizon": {"many": (13, 6), "multi": (17, 7), "single": (30, 22)},
        "clutter": {"dense": (18, 13), "medium": (16, 5), "sparse": (26, 17)},
        "scene": {"brown_photostudio": (30, 18), "home_office": (30, 17)},
    }
    assert block["overall"]["episodes"] == 60 and block["overall"]["successes"] == 35
    for level in block["by_axis"]["horizon"].values():
        assert level["ci_low"] <= level["success_rate"] <= level["ci_high"]
    # With the default minimum every level survives; a stricter one pools the small skill level away.
    strict = axes.aggregate_axes(rows, tags, min_episodes=11)["by_axis"]["skill"]
    assert set(strict) == {"container", "place_on"}
