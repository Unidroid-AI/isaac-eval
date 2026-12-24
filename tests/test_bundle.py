# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The benchmark bundle comes from --bundle-dir, $ISAAC_EVAL_BUNDLE_DIR or the udcli cache."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from udbench import Cache

from isaac_eval.benchmark import orchestrate
from isaac_eval.benchmark.bundle import BUNDLE_DIR_ENV, EXIT_CONFIG_ERROR, bundle_dir_arg, find_bundle

ENV_ID = "franka-tabletop-v13"
CONFIG = f"runtime: brain\ntask_type: manipulation.multitask\ntask_name: T\nbenchmark_env_id: {ENV_ID}\n"


@pytest.fixture(autouse=True)
def cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    # Set first, so that what find_bundle exports is undone after the test.
    monkeypatch.setenv(BUNDLE_DIR_ENV, "")
    monkeypatch.setenv("UNIDROID_CACHE_DIR", str(tmp_path / "bench-cache"))
    return tmp_path / "bench-cache"


def make_bundle(path: Path, env_id: str = ENV_ID, extra: str = "") -> Path:
    path.mkdir(parents=True)
    (path / "manifest.yaml").write_text(
        f"id: {env_id}\nname: Franka\ncategory: manipulation\nversion: '13'\n{extra}"
    )
    (path / "benchmark.yaml").write_text("version: 1\ntasks: []\n")
    return path


def test_bundle_dir_arg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    assert bundle_dir_arg(None) is None
    monkeypatch.setenv(BUNDLE_DIR_ENV, str(tmp_path))
    assert bundle_dir_arg(None) == str(tmp_path)
    assert bundle_dir_arg("/benchmark/x") == "/benchmark/x"


def test_a_given_folder_wins_and_is_passed_on(tmp_path: Path):
    Cache().link(make_bundle(tmp_path / "linked"))
    given = make_bundle(tmp_path / "given" / "wrapped")
    bundle = find_bundle(str(tmp_path / "given"), ENV_ID)
    assert bundle.path == given.resolve()
    assert os.environ[BUNDLE_DIR_ENV] == str(given.resolve())


def test_a_given_folder_may_have_another_id(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    mounted = make_bundle(tmp_path / "benchmark" / "franka-tabletop")
    assert find_bundle(str(mounted), "franka-tabletop").id == ENV_ID
    assert f"benchmark franka-tabletop is served by bundle {ENV_ID}" in capsys.readouterr().out


def test_the_udcli_cache_is_used_without_a_folder(tmp_path: Path):
    source = make_bundle(tmp_path / "source")
    Cache().link(source)
    assert find_bundle(None, ENV_ID).path == source.resolve()
    assert not os.environ[BUNDLE_DIR_ENV]


def test_wrong_or_missing_bundle(tmp_path: Path, cache: Path):
    with pytest.raises(FileNotFoundError, match="udcli bench download franka-tabletop-v13"):
        find_bundle(None, ENV_ID)
    with pytest.raises(FileNotFoundError, match="manifest.yaml"):
        find_bundle(str(tmp_path), ENV_ID)
    make_bundle(cache / "franka-tabletop-v12" / "bundle")
    with pytest.raises(ValueError, match="holds benchmark 'franka-tabletop-v13'"):
        find_bundle(None, "franka-tabletop-v12")


def run_orchestrate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *argv: str) -> Path | None:
    """The bundle folder that the workers get."""
    seen = []

    def run_workers(config, manifest, output_dir, *, bundle_dir=None):
        seen.append(bundle_dir)
        raise KeyboardInterrupt

    monkeypatch.setattr(orchestrate, "load_manifest", lambda path: path)
    monkeypatch.setattr(orchestrate, "run_workers", run_workers)
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG)
    with pytest.raises(KeyboardInterrupt):
        orchestrate.main(["--config", str(config), "--output-dir", str(tmp_path / "out"), *argv])
    return seen[0]


def test_workers_get_the_bundle_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(orchestrate.EvalConfig, "validate", lambda self: None)
    bundle = make_bundle(tmp_path / "given")
    assert run_orchestrate(monkeypatch, tmp_path, "--bundle-dir", str(bundle)) == bundle.resolve()
    monkeypatch.setenv(BUNDLE_DIR_ENV, "")
    assert run_orchestrate(monkeypatch, tmp_path, "--manifest", "own.yaml") is None


def test_a_manifest_does_not_excuse_a_wrong_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(orchestrate.EvalConfig, "validate", lambda self: None)
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG)
    argv = ["--config", str(config), "--manifest", "own.yaml", "--bundle-dir", str(tmp_path / "nowhere")]
    with pytest.raises(SystemExit) as exc:
        orchestrate.main(argv)
    assert exc.value.code == EXIT_CONFIG_ERROR


@pytest.mark.parametrize("key", ["scenes", "preset_scenes"])
def test_scene_check_reads_the_bundle(tmp_path: Path, key: str):
    from types import SimpleNamespace

    from isaac_eval.domain.errors import EnvironmentError
    from isaac_eval.managers.env_manager import EnvironmentManager

    Cache().link(make_bundle(tmp_path / "source", extra=f"{key}:\n- scene_id: Kitchen\n- scene_id: office\n"))

    def check(*scenes, env_id=ENV_ID):
        combos = [{"env_id": env_id, "scene": scene} for scene in scenes]
        EnvironmentManager(SimpleNamespace(env_scenes=combos)).verify_scenes_available()

    check(0, 1, "kitchen", "Office")
    with pytest.raises(EnvironmentError, match="Scene index 2.*Scene ID 'garage'"):
        check(2, "garage")
    with pytest.raises(EnvironmentError, match="udcli bench download other"):
        check(0, env_id="other")


def test_orchestrate_exits_with_config_error_code_before_workers(tmp_path: Path):
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("runtime: brain\ntask_type: manipulation.multitask\ntask_name: ''\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        orchestrate.main(["--config", str(bad_cfg)])
    assert exc.value.code == EXIT_CONFIG_ERROR
