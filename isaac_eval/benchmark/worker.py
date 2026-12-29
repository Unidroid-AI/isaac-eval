# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac process for one GPU. Started by ``evaluate.py --worker``."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
from pathlib import Path

from isaac_eval.benchmark.expand import EpisodeJob, Shard


def main() -> None:
    """Start the simulator once and run every group assigned to this GPU."""
    from isaac_eval.utils.launch import add_launcher_args, simulator

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--group", required=True)
    pre_args, _ = pre.parse_known_args()
    payload = json.loads(Path(pre_args.group).read_text(encoding="utf-8"))
    if payload.get("device") and "--device" not in sys.argv:
        sys.argv.extend(["--device", payload["device"]])

    parser = argparse.ArgumentParser(description="Run one evaluation GPU")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--group", required=True)
    parser.add_argument("--output", required=True)
    add_launcher_args(parser)
    args_cli = parser.parse_args()
    output = Path(args_cli.output)
    output.write_text("", encoding="utf-8")
    groups = payload.get("groups") or [{"shards": payload["shards"]}]
    run = _Run(payload)
    try:
        with simulator(lambda: run.cfg(groups[0]), vars(args_cli), cameras=bool(payload.get("enable_cameras"))) as cfg:
            for index, group in enumerate(groups):
                run.group(group, cfg if index == 0 else run.cfg(group), output)
            # Before the simulator closes: that can end the process.
            run.close()
    finally:
        run.close()


class _Run:
    """The task, the policy and the brain connection of one worker."""

    def __init__(self, payload: dict):
        self.payload = payload
        self.cfg_cls = None
        self.client = None
        self.runtime = None
        self.observation: dict | None = None

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None

    def _start(self) -> None:
        """Import the task and connect to the brain, whose camera request is part of the config."""
        payload = self.payload
        module_name, class_name = payload["cfg_entry"].split(":")
        cfg_cls = getattr(importlib.import_module(module_name), class_name)
        if payload.get("task_module"):
            importlib.import_module(payload["task_module"])
        if payload.get("runtime") == "brain":
            from isaac_eval.runtime.brain import BrainRuntime
            from brain_comm.client import BrainClient

            # Connect before the first scene so a brain that is still loading is waited for here.
            self.client = BrainClient(
                payload["socket"],
                timeout_s=float(payload["step_timeout_s"]),
                connect_wait_s=float(payload.get("connect_wait_s", 0.0)),
            )
            self.observation = observation_request(self.client.connect().get("observation"))
            self.runtime = BrainRuntime(self.client)
        self.cfg_cls = cfg_cls

    def cfg(self, group: dict):
        """Config of the environment that runs ``group``."""
        if self.cfg_cls is None:
            self._start()
        payload, cfg_cls, shards = self.payload, self.cfg_cls, group["shards"]
        first = shards[0]
        extra = {}
        if self.observation is not None and _accepts(cfg_cls, "observation"):
            extra["observation"] = self.observation
        if payload.get("bundle_path") and _accepts(cfg_cls, "bundle_path"):
            extra["bundle_path"] = payload["bundle_path"]
        if first.get("mixed"):
            if not _accepts(cfg_cls, "scenes"):
                raise RuntimeError(f"{payload['cfg_entry']} cannot build a stage with different objects per env")
            # The stage is built for these jobs, env by env.
            extra["scenes"] = [(job["task_id"], job["scene_id"]) for job in first["jobs"]]
        cfg = cfg_cls(
            task_id=first["task_id"],
            scene=first["scene_id"],
            variant=first["variant"],
            composer=first["composer"],
            pose_jitter_m=first["pose_jitter_m"],
            env_id=payload.get("benchmark_env_id"),
            num_envs=_num_envs(shards),
            **extra,
        )
        from isaac_eval.utils.determinism import repeatable_physics

        return repeatable_physics(cfg)

    def group(self, group: dict, cfg, output: Path) -> None:
        """Run the episodes of one group and append a JSON line for each to ``output``."""
        import gymnasium as gym

        from isaac_eval.benchmark.lockstep import run_shard
        from isaac_eval.utils.determinism import apply_determinism
        from isaac_eval.utils.stack import describe_stack

        payload, shards = self.payload, group["shards"]
        print(
            f"[INFO] scene {shards[0]['task_id']} / {shards[0]['scene_id']} ({_num_envs(shards)} envs)",
            flush=True,
        )
        env = gym.make(payload["task_name"], cfg=cfg)
        unwrapped = env.unwrapped
        runtime = self.runtime
        if payload.get("runtime") != "brain":
            from isaac_eval.runtime.in_process import InProcessRuntime
            from isaac_eval.utils.policy_loader import load_policy_from_checkpoint

            runtime = InProcessRuntime(load_policy_from_checkpoint(payload["policy_path"], payload["task_name"], env))
        stack = describe_stack(cfg)
        lines: list[str] = []
        try:
            for shard_payload in shards:
                apply_determinism(int(shard_payload["jobs"][0]["seed"]))
                shard = _shard(shard_payload)
                _prepare_jobs(unwrapped, shard)
                records = run_shard(
                    unwrapped,
                    runtime,
                    shard,
                    open_loop_horizon=int(payload["open_loop_horizon"]),
                    max_steps=int(payload["max_steps"]),
                )
                lines.extend(json.dumps({**record, "stack": stack}) for record in records)
            # Before the env closes: freeing GPU objects can crash, and so can the next scene. Neither may cost
            # finished episodes.
            with output.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
        finally:
            env.close()


def _num_envs(shards: list[dict]) -> int:
    return max(len(shard["jobs"]) for shard in shards)


MAX_CAMERAS = 16
IMAGE_SIDE_RANGE = (16, 4096)
"""Pixel bounds for each side of a requested ``image_hw``."""


def observation_request(raw) -> dict:
    """The brain's camera request, reduced to ``cameras`` and ``image_hw``.

    The brain process runs submission code, so the request is untrusted. Any other
    key, or a value of the wrong type or size, is rejected.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("brain observation request must be a mapping")
    unknown = set(raw) - {"cameras", "image_hw"}
    if unknown:
        raise ValueError(f"brain observation request has unknown keys {sorted(unknown)}")
    request: dict = {}
    if "cameras" in raw:
        cameras = raw["cameras"]
        if (
            not isinstance(cameras, list)
            or len(cameras) > MAX_CAMERAS
            or not all(isinstance(name, str) and name.isidentifier() for name in cameras)
        ):
            raise ValueError(f"brain observation cameras must be at most {MAX_CAMERAS} identifier names")
        request["cameras"] = list(cameras)
    if "image_hw" in raw:
        size = raw["image_hw"]
        low, high = IMAGE_SIDE_RANGE
        if (
            not isinstance(size, list)
            or len(size) != 2
            or not all(type(side) is int and low <= side <= high for side in size)
        ):
            raise ValueError(f"brain observation image_hw must be two integers in [{low}, {high}]")
        request["image_hw"] = list(size)
    return request


def _prepare_jobs(env, shard: Shard) -> None:
    if hasattr(env, "set_episode_jobs"):
        env.set_episode_jobs(shard.jobs)


def _shard(payload: dict) -> Shard:
    jobs = tuple(EpisodeJob(**job) for job in payload["jobs"])
    return Shard(
        task_id=payload["task_id"],
        scene_id=payload["scene_id"],
        composer=payload["composer"],
        variant=payload["variant"],
        pose_jitter_m=payload["pose_jitter_m"],
        jobs=jobs,
        pack=payload.get("pack", ""),
        mixed=bool(payload.get("mixed", False)),
    )


def _accepts(builder, name: str) -> bool:
    """Whether a cfg builder declares a keyword, so tasks without it are called as before."""
    try:
        return name in inspect.signature(builder).parameters
    except (TypeError, ValueError):
        return False
