# Offline dense decision prototype

This is a separate local candidate for a later training run. It has not been
uploaded or evaluated on Trajectory. The current decision-v11 run is unchanged.

The actor receives the same `league_v4.harness.observation` and emits exactly
one full-control `physics_v3.schema` shot. The first shot and every frozen
continuation shot use the same guarded `Game.play` transition as the playable
interface. The exact step-49 deployment plays both seats to a winner after
the actor's shot. A frozen invalid response forfeits the seat at the table.
Requests, physics faults, incomplete frozen replies, and a continuation that
reaches the 79-follow-up-shot cap remain ungraded errors.

An invalid actor response or physical foul scores **0**. A legal actor 8-ball
finish scores **1**. For every other shot, the reward is
`0.75 * completed_game_win + 0.25 * transition_quality`, using
`league_v9.reward.transition_quality` on the *immediate* successor, before
the frozen continuation moves any balls. This provides more distinct rewards
for legal losses and wins than the v11 four-level first-shot proxy. The
transition quality is a geometric direct-pot opportunity heuristic, so only
fresh independent full-game matches can establish actual strategic gain.

The spec reuses the frozen v10 pilot's 750 train and 75 development task IDs,
scenarios, and hashes. `decision_v12.packaging.stage_runtime` builds a private
context with the verified v8 guarded physics shim and the additional v9/v6
reward dependencies. No cloud resource is created by staging or tests. A
version-specific launcher still needs to be wired to upload, diagnose,
baseline, budget, and start a v12 run if this reward is selected.

Local verification:

```sh
uv run python -m unittest tests.test_decision_v12 -v
uv run python -m unittest tests.test_decision_v12_counterfactual -v
```

The read-only counterfactual analyzer accepts only a completed, fully native
decision-v11 calibration evaluation. It audits the exact 15 pinned states and
eight attempts per state, recovers the actor shot and completed-game outcome,
replays every valid shot with the guarded staged `Game.play`, requires the
first event to match the native v11 explanation, and prints v11 versus
hypothetical v12 reward spans. Invalid actor shots remain zero and have no
physical shot to replay. It creates no Trajectory resources:

```sh
uv run python decision_v12_counterfactual.py --run-id evr_0527dabadbf44c0c871afdc8d0e27c87
uv run python decision_v12_counterfactual.py --run-id evr_1fa399a28f284ddb8b7ac1973c7194a7
```

The verified local reports are
`decision_v12_counterfactual_temp1.0_report.json` and
`decision_v12_counterfactual_temp1.5_report.json`. The new reward changes
zero-span state groups from 11 to 10 and from 10 to 9, respectively, out of
15; the added span is only 0.000215 in both. Groups with a material span of
at least 0.02 remain 4 and 5. This is insufficient evidence that v12 would
fix v11's flat training signal. The temperature-2.0 calibration had a native
truncation and is excluded by the strict completeness gate.

## Opt-in two-probe calibration (protocol v2)

`decision_v12.probe.ProbeSession` is a separate research protocol. It gives the
actor two non-mutating, full-v3 shot previews from the same pinned pre-shot
state. Each preview uses a fresh guarded `Game.play` and returns only immediate
physics and the legal successor table: first contact, foul, called pot,
pocketed balls, next group/turn/placement/targets, and ball coordinates. It
exposes no reward proxy or frozen continuation result.
The final full-v3 shot starts from the original state and can differ from both
probes. Invalid preview JSON returns a schema error and consumes a preview;
guarded physics errors abort the rollout. Raw/action/event SHA-256 hashes and
an independent final first-event replay support audit.

The direct deployment smoke launcher has two commands. Its file name is
historical; its current prompt and reports identify
`two-probe-guarded-physics-only-v2`. Earlier v1 smoke cases are not mixed with
v2 results.

```sh
uv run python decision_probe_v1.py plan --states 1 --repeats 1
uv run python decision_probe_v1.py submit --task-id 0 --split test --repeats 1 \
  --output decision_probe_v1_smoke_report.json
uv run python -m unittest tests.test_decision_probe_v1 -v
```

`plan` makes no Trajectory call. `submit` calls the pinned step-49 Qwen
deployment for three actor turns at temperature 1.0, then grades the first
probe and final shot using frozen temperature-0 games. An identical canonical
first and final shot reuses the final grade. This direct trajectory reward log
is not a managed evaluation's native grade.

The separate **managed evaluation-only** spec uses the same v2 protocol. Its
15 pinned test states can be run twice for a 30-case preflight or eight times
for a 120-case gate. Each state/repeat has a unique task ID. The report fails
closed unless every case has three native actor turns, a single native
`ENV_DONE` final reward, an `ENV_DONE` frozen trajectory, and exact guarded
replay of the actor-visible dialogue and shot events. It reports first-probe
versus final rewards, valid distinct-action reward spans, token usage, and
actor/frozen latency. The cloud commands are explicit:

```sh
uv run python decision_probe_calibrate.py plan --repeats 2
uv run python decision_probe_calibrate.py upload --repeats 2
uv run python decision_probe_calibrate.py submit --repeats 2
uv run python decision_probe_calibrate.py report --repeats 2 --run-id evr_... \
  --output decision_probe_managed_r2_report.json
uv run python -m unittest tests.test_decision_probe_calibration -v
```

Use `--repeats 8` for the full gate. `plan` is offline, `upload` creates only
the calibration spec, and `submit` starts only a detached evaluation. The
prospective training spec is separate and would run **one** frozen continuation
on the final shot per trajectory. Inference must use the same v2 probe prompt
and immediate feedback if this protocol is used for training.
