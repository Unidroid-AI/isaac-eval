# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The simulator starts in the order each Isaac Lab needs, and a failed run is never reported as a clean exit."""

import sys
import types
from contextlib import contextmanager

import pytest

from isaac_eval.utils import launch


@pytest.fixture
def events(monkeypatch) -> list:
    """Stub of ``isaaclab.app`` that records what is called."""
    seen: list = []

    class AppLauncher:
        def __init__(self, args):
            seen.append(("app", args))
            self.app = types.SimpleNamespace(close=lambda: seen.append("app closed"))

    @contextmanager
    def launch_simulation(cfg, args):
        seen.append(("launch", cfg, args))
        try:
            yield
        finally:
            seen.append("launch closed")

    app = types.ModuleType("isaaclab.app")
    app.AppLauncher, app.launch_simulation = AppLauncher, launch_simulation
    monkeypatch.setitem(sys.modules, "isaaclab", types.ModuleType("isaaclab"))
    monkeypatch.setitem(sys.modules, "isaaclab.app", app)
    return seen


def _cfg(seen):
    seen.append("cfg")
    return "the cfg"


def test_isaac_lab_3_0_starts_the_app_before_the_task_is_imported(events, monkeypatch):
    monkeypatch.setattr(launch, "app_comes_first", lambda: True)
    with launch.simulator(lambda: _cfg(events), {"device": "cuda:0"}, cameras=True) as cfg:
        events.append(cfg)
    assert events == [("app", {"device": "cuda:0", "enable_cameras": True}), "cfg", "the cfg", "app closed"]


def test_isaac_lab_3_1_starts_from_the_config(events, monkeypatch):
    monkeypatch.setattr(launch, "app_comes_first", lambda: False)
    with launch.simulator(lambda: _cfg(events), {"device": "cuda:0"}, cameras=True) as cfg:
        events.append(cfg)
    assert events == ["cfg", ("launch", "the cfg", {"device": "cuda:0"}), "the cfg", "launch closed"]


def test_isaac_sim_is_not_closed_after_an_error(events, monkeypatch):
    monkeypatch.setattr(launch, "app_comes_first", lambda: True)
    with pytest.raises(ValueError), launch.simulator(lambda: _cfg(events), {}):
        raise ValueError("a failed scene")
    assert "app closed" not in events


def test_a_task_without_a_config_is_refused_on_3_1(events, monkeypatch):
    monkeypatch.setattr(launch, "app_comes_first", lambda: False)
    with pytest.raises(RuntimeError, match="config"), launch.simulator(lambda: None, {}):
        pass


@pytest.mark.parametrize("found, first", [(None, True), (types.SimpleNamespace(), False)])
def test_the_isaac_sim_package_of_3_1_tells_the_versions_apart(monkeypatch, found, first):
    monkeypatch.setattr(launch.importlib.util, "find_spec", lambda name: found)
    assert launch.app_comes_first() is first
