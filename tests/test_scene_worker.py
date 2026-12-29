# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A checkpoint run leaves the simulator and the task package to a spawned worker."""

import importlib.util
import json
import os
import sys

import pytest

pytest.importorskip("torch")

from isaac_eval.core.evaluator import IsaacLabEvaluator
from isaac_eval.domain.config import EvalConfig
from isaac_eval.domain.errors import EnvironmentError, EvaluationRuntimeError

_LAUNCHER = """
import json, os, sys
class AppLauncher:
    def __init__(self, args):
        seen = {"pid": os.getpid(), "torch": "torch" in sys.modules, "args": args}
        json.dump(seen, open(os.environ["SEEN_FILE"], "w"))
        raise RuntimeError("no simulator in this test")
"""


@pytest.fixture
def config(tmp_path, monkeypatch) -> EvalConfig:
    """Config of a task package that fails when it is imported, next to a stub of ``isaaclab.app``."""
    package = tmp_path / "task-demo" / "source" / "demo_task"
    (package / "tasks").mkdir(parents=True)
    (package / "__init__.py").write_text("raise RuntimeError('imported without a simulator')")
    policy = tmp_path / "task-demo" / "best_policy" / "best_policy.pt"
    policy.parent.mkdir()
    policy.touch()
    stub = tmp_path / "stub" / "isaaclab"
    stub.mkdir(parents=True)
    (stub / "__init__.py").touch()
    (stub / "app.py").write_text(_LAUNCHER)
    monkeypatch.syspath_prepend(str(package.parent))
    monkeypatch.syspath_prepend(str(stub.parent))
    monkeypatch.setenv("SEEN_FILE", str(tmp_path / "seen.json"))
    path = tmp_path / "eval.yaml"
    path.write_text(json.dumps({
        "task_name": "Demo-v0",
        "task_module": "demo_task.tasks",
        "task_type": "manipulation.multitask",
        "category": "manipulation",
        "num_envs": 1,
        "enable_cameras": True,
        "env_scenes": [{"env_id": "e", "scene": 0}],
    }))
    return EvalConfig.from_yaml(path)


def test_default_policy_is_found_without_importing_the_task(config, tmp_path):
    assert config.policy_path == str(tmp_path / "task-demo" / "best_policy" / "best_policy.pt")


@pytest.mark.skipif(
    importlib.util.find_spec("isaaclab_isaacsim") is not None, reason="Isaac Lab 3.1 imports the task before it starts"
)
def test_worker_starts_the_simulator_in_a_fresh_process(config, tmp_path):
    import torch  # noqa: F401  # loaded here, so a forked worker would have it too

    evaluator = IsaacLabEvaluator(config, launcher_args={"device": "cuda:0"})
    with pytest.raises(EvaluationRuntimeError, match="exit 1"):
        evaluator.run_campaign(policy=None)

    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen["pid"] != os.getpid()
    assert not seen["torch"]
    assert seen["args"] == {"device": "cuda:0", "enable_cameras": True}
    assert "demo_task" not in sys.modules


def test_missing_task_module_is_reported_before_a_worker_starts(config):
    config.task_module = "no_such_task_package"
    with pytest.raises(EnvironmentError, match="no_such_task_package"):
        IsaacLabEvaluator(config)
