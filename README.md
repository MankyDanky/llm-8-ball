# 8-ball shot selection with Trajectory

## Physics-backed version

The current experiment is in [physics/engine.py](physics/engine.py) and [physics_run.py](physics_run.py). It uses Pooltool 0.6.0 for event-based cue impact, spin, ball motion, collisions, cushions, and pockets. The model emits continuous `angle_deg`, `power`, `side_spin`, and `top_spin` values for each complete on-table ball layout. Run `uv run python physics_run.py status` to inspect the remote experiment. The cloud Dockerfile installs and warms the simulator independently of this laptop.

Pooltool is a realistic open billiards simulator, but this setup is **not calibrated to GamePigeon's proprietary physics or controls**. It currently trains on single-turn layouts with 4–7 balls, not full matches or break shots. Its reward combines simulated outcomes with a small aiming signal. These constraints matter when interpreting any score change.

For a local physics check after `uv sync`, install the simulator into the environment with `uv pip install --python .venv/bin/python pooltool-billiards==0.6.0`, then run `.venv/bin/python physics/generate.py`. The cloud runtime installs its own dependencies from [physics/Dockerfile](physics/Dockerfile).

This is a first, runnable Trajectory training spec for a small LLM. The model sees four candidate shots and chooses one ID. A deterministic grader rewards the choice's value relative to the best candidate. The 80 generated tasks have fixed 64/16 train/test splits.

The grader is an **approximate strategy proxy**, using legality, cut angle, travel distances, blockers, scratch risk, cue-ball position, and safety quality. It is not a physics simulator or an official 8-ball rules engine. Replace it with your real game simulator or match results before treating a higher score as stronger real-world play.

## Setup

Requires Python 3.11+ and a [Trajectory](https://docs.trajectory.ai/quickstart) account. The SDK is pinned in `pyproject.toml` and `uv.lock`.

```sh
uv sync
uv run tj login --no-browser
uv run tj whoami --json
```

For unattended runs, set `TRAJECTORY_API_KEY` in your environment instead. Do not put a key in this repository.

## Run

Each command starts its remote operation and prints an ID and platform link. Use `status` to inspect progress before moving to the next step. Check the model catalog and Trajectory pricing before starting runs.

```sh
uv run python trajectory_run.py models
uv run python trajectory_run.py diagnose
uv run python trajectory_run.py status
uv run python trajectory_run.py upload
uv run python trajectory_run.py eval
uv run python trajectory_run.py status
uv run python trajectory_run.py train --steps 3
uv run python trajectory_run.py status
uv run python trajectory_run.py checkpoint-eval
uv run python trajectory_run.py status
```

The default model is `Qwen/Qwen3.5-4B`; pass `--model` to select another supported model. The initial training run uses three steps, four task groups per step, and four trajectories per group. Trajectory can collect extra trajectories if groups provide no learning signal; monitor the run before increasing steps. Inspect `client.rl.list_options(bench_id=..., base_model_slug=...)` and [Trajectory pricing](https://docs.trajectory.ai/reference/models-and-pricing) before larger runs.

The script stores remote IDs in ignored `.trajectory-state.json`. Keep this file if you need to resume status checks. Training and checkpoint evaluation use the same uploaded spec version and held-out split as the baseline.

## Local check

```sh
uv run python runtime/grader.py
uv run python -c "from runtime.grader import load_task, prompt; print(prompt(load_task(0)))"
```

Regenerating tasks is deterministic, but upload a new spec version if you change the grader or task data. The model only receives the rendered prompt through the harness; it has no file or shell tools in this spec.
