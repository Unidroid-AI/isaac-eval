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


def test_a_benchmark_asks_the_physics_engine_to_repeat_itself():
    from types import SimpleNamespace

    from isaac_eval.utils.determinism import repeatable_physics

    lab31 = SimpleNamespace(sim=SimpleNamespace(physics=SimpleNamespace(deterministic=False)))
    assert repeatable_physics(lab31).sim.physics.deterministic is True
    lab31.sim.physics.deterministic, lab31.exact_repeats = False, False
    assert repeatable_physics(lab31).sim.physics.deterministic is False
    for other in (SimpleNamespace(), SimpleNamespace(sim=SimpleNamespace(physics=None)), SimpleNamespace(sim=SimpleNamespace(physics=SimpleNamespace()))):
        assert repeatable_physics(other) is other  # Isaac Lab 3.0 has no such switch
        assert not hasattr(getattr(getattr(other, "sim", None), "physics", None), "deterministic")
