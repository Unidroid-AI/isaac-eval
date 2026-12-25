# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An in-process run names the task of every episode when the env knows it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from isaac_eval.core.episode_runner import EpisodeRunner


class TwoTasks:
    num_envs = 2
    step_dt = 0.1
    max_episode_length = 5

    def __init__(self, names):
        self.names, self.steps, self.unwrapped = names, 0, self
        self.task_completed = self.task_failed = torch.zeros(2, dtype=torch.bool)
        self.action_space = SimpleNamespace(sample=lambda: torch.zeros(2, 1), shape=(2, 1))

    def reset(self, seed=None):
        self.steps = 0
        return torch.zeros(2, 1), {}

    def step(self, action):
        self.steps += 1
        done = torch.tensor([self.steps == 2, self.steps == 3])
        return torch.zeros(2, 1), torch.zeros(2), done, torch.zeros(2, dtype=torch.bool), {}


def run(env):
    config = SimpleNamespace(
        task_name="two-tasks",
        task_type="manipulation.multitask",
        enable_logging=False,
        log_dir=None,
        max_episode_steps=5,
        num_episodes=1,
        num_envs=2,
    )
    return EpisodeRunner(config).run_episode(env, lambda obs: torch.zeros(2, 1), "all", "bundle", 1, 0)


def test_each_episode_names_its_task():
    env = TwoTasks(["a", "b"])
    env.episode_task_ids = lambda: env.names
    assert [episode.extra["task_id"] for episode in run(env)] == ["a", "b"]


def test_a_scene_that_broke_down_is_marked():
    env = TwoTasks([])
    env.task_invalid = [False, True]
    assert ["invalid_physics" in episode.extra for episode in run(env)] == [False, True]


def test_an_env_without_tasks_is_left_alone():
    assert all("task_id" not in episode.extra for episode in run(TwoTasks([])))


def test_an_env_rests_once_its_episode_is_over():
    env = TwoTasks([])
    rested = []
    env.rest = lambda ids: rested.append((env.steps, list(ids)))
    run(env)
    assert rested == [(2, [0]), (3, [1])]


def test_a_wrong_number_of_names_is_an_error():
    env = TwoTasks(["a"])
    env.episode_task_ids = lambda: env.names
    with pytest.raises(Exception, match="1 names for 2 envs"):
        run(env)
