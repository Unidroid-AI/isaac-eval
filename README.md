<div align="center">

<a href="https://unidroid.ai">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Unidroid-AI/.github/main/profile/assets/logo-horizontal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Unidroid-AI/.github/main/profile/assets/logo-horizontal-light.svg">
    <img alt="Unidroid" src="https://raw.githubusercontent.com/Unidroid-AI/.github/main/profile/assets/logo-horizontal-light.svg" width="320">
  </picture>
</a>

### isaac-eval: the Isaac Lab evaluation harness

Runs a challenge submission on a benchmark and writes the score validators read.

![Isaac Sim](https://img.shields.io/badge/IsaacSim-6.1-silver)
![Isaac Lab](https://img.shields.io/badge/IsaacLab-3.0-silver)
![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)

[**Website**](https://unidroid.ai) &nbsp;|&nbsp; [**Challenges**](https://unidroid.ai/challenges) &nbsp;|&nbsp; [**Docs**](https://unidroid.ai/docs) &nbsp;|&nbsp; [**Discord**](https://discord.gg/t9bffmszS4) &nbsp;|&nbsp; [**X**](https://x.com/UnidroidAI)

</div>

---

Covers the `task-*` campaigns (navigation, manipulation and more). The score is written to `evaluation_result.json`.

## Requirements

- Isaac Sim 6.1 and Isaac Lab 3.0
- `udcli` (downloads benchmarks from Unidroid BenchHub)
- a `task-*` campaign package
- `brain-comm` (only for `runtime: brain`)

## Install

```bash
pip install unidroid-cli
udcli bench download <benchmark_id>
cd isaac-eval && pip install -e .
cd ../<task-*> && pip install -e .
```

## Run

```bash
isaac-eval --config configs/task-franka-tabletop.yaml --viz none
```

`python scripts/evaluate.py` is equivalent. `--viz none` runs without a window (Isaac Lab 3 has no `--headless`).
Campaign configs live in [configs/](configs/).

The config picks the runtime:

| Runtime | Behavior |
|---|---|
| `brain` | One Isaac process per GPU, each connected to a brain socket in `brain.socket_dir` |
| other | Loads a checkpoint into the Isaac process. Each entry of `env_scenes` gets its own process, one after another |

With `runtime: brain`, `placement: paired` puts worker `i` and `brain-i.sock` on GPU `i`. `placement: split` gives the first half of the GPUs to brains.

### Pre-fetched bundles

By default the benchmark named by `benchmark_env_id` comes from the `udcli` cache (`~/.unidroid/bench-cache`). To use a bundle in another folder:

```bash
isaac-eval --config configs/task-franka-tabletop.yaml --viz none --bundle-dir /benchmark/franka-tabletop
```

`ISAAC_EVAL_BUNDLE_DIR` does the same. The folder needs a `manifest.yaml` with an `id`. The bundle is used even when that is not `benchmark_env_id`,
because BenchHub may list a bundle under another id. `isaac-eval` never downloads anything. Read-only mounts work.

A BenchHub benchmark with `format: isaac-eval` (`manifest.yaml`, `benchmark.yaml`, assets) is the same kind of bundle.
To try one locally: `udcli bench download <id>`. For a bundle you are working on: `udcli bench link-local <folder>`.

A `benchmark.yaml` row that names only `task_id` takes its scene and instruction from a file whose place the
`schema` of `manifest.yaml` sets:

| `schema` | File | Scene id |
|---|---|---|
| absent or `tabletop/1` | `scenes/<task_id>-<scene_id>.json` | the file's `scene_id` |
| `tabletop/2` | `tasks/<task_id>.json` (tabletop-bench-gen) | the file's `layout`, which must equal the row's |

The task package reads the same key (for `task-franka-tabletop`, `franka_tabletop.scenes.layout`).

## Results

```
<log_dir>/
├── results.json              per-episode records
├── summary.txt               printed at the end of the run
├── config.yaml               the resolved config
└── evaluation_result.json    the score validators read
```

A checkpoint run writes the first three files to `<log_dir>/eval_run_<timestamp>/` and `evaluation_result.json` to
the working directory. `--result-path` overrides where `evaluation_result.json` goes.

### Per-axis results

The score is one number. The same episodes can also be broken down by **axis** (`skill`, `horizon`, `clutter`,
`scene`, `instruction`, `layout`): success rate, with a Wilson 95% interval, for each level of an axis. The task
package decides which levels an episode has. `isaac-eval` looks for `<task_package>.axes:tags_for(bundle_dir, task_id,
scene_id, variant) -> {axis: level}` (or the `module:function` in the `axes_entry` config key) and calls it once per
(task, scene, variant). A task package without the hook, or a hook that fails, simply gives no breakdown.

- Tags ride on the episode jobs but are **not** part of the job id, the seed or the score, and are not sent to workers.
  Scores and seeds are identical with or without the hook.
- A level needs at least `min_axis_episodes` episodes (default 10); smaller levels are pooled into `other`, and an
  axis left with a single level is dropped.
- Output: `results.json` carries each episode's `tags` and `report.axes`; `evaluation_result.json` carries the same
  aggregates under `metadata.axes`; the console prints them at the end of the run. `summary.txt` does **not** include
  them, because it is public before the private phase is revealed.
- Only aggregates leave the run: no task, scene or seed names, no per-episode rows.

## License

[BSD-3-Clause](LICENSE). Copyright (c) 2026 Unidroid.
