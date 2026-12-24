# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A result names the simulator, the GPU, and the task's physics and rules."""

from types import SimpleNamespace

from isaac_eval.utils.stack import describe_stack, distinct_stacks


def _cfg(**fields):
    return SimpleNamespace(sim=SimpleNamespace(device="cpu"), **fields)


def test_a_task_adds_its_physics_and_rules():
    stack = describe_stack(_cfg(run_info={"physics": "newton-mjwarp", "success_rules": "strict-1"}))
    assert (stack["physics"], stack["success_rules"]) == ("newton-mjwarp", "strict-1")


def test_a_task_without_run_info_is_described_too():
    assert "physics" not in describe_stack(_cfg())
    assert "gpu" not in describe_stack(_cfg())


def test_unlike_gpus_are_all_listed():
    a, b = {"gpu": "A"}, {"gpu": "B"}
    assert distinct_stacks([{"stack": a}, {"stack": dict(a)}, {}, {"stack": b}]) == [a, b]
