# Completed shot gate for the v4-shot SFT batch-one fallback

The batch-one SFT run failed internally after **11 of 20 planned updates**.
Its deployable step-11 checkpoint completed one exploratory guarded-shot
evaluation. The [strict native comparison](sft_step11_shot_gate_report.json)
found no credible gain over playable step 49, so this checkpoint will receive
no league, final-game, or direct Claude/GPT evaluation. The
validation-only SFT baseline also failed internally; validation was disabled
on this pilot. Training loss checks optimization only. Keep the playable
checkpoint at step 49. Nothing in this report submits a resource by itself.

## Frozen references and launcher fix

The exact playable source is training run
`trn_6ccf4637e4cf4695a86fa98d10de3278`, checkpoint
`cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0`, and frozen opponent deployment
`dpy_03a842c9aa154fc48ab6e6334adb1896`. Use Qwen3.6-35B-A3B, reasoning
off, temperature zero, and the settings pinned in each existing v9 reporter.

| Test | Immutable benchmark | Frozen runtime | Native step-49 baseline |
| --- | --- | --- | --- |
| Guarded physics v9, 1,200 shots from 141 racks | `bm_d49535d145e6476089df3d2bcb9ff03c` | `rt_c7bfc13786b4494abbb8f0c23a622ecb` | `evr_510b48b98d3b45b98d959d870c7dd51a` |
| Guarded league v9, 40 post-break racks in both seats | `bm_5f53308b998e4a4fb02108ba442aa81d` | `rt_182e1846039b4228bc77a6cec1f752e8` | `evr_b3632613e70c44a1ba16a2f255f2c844` |

Both source baseline runs already completed exact native test coverage and have
saved audit reports. The current staged runtime hashes differ from the hashes
recorded when these immutable specs were uploaded, so the original launchers'
automatic spec lookup cannot reach them. The `--existing-bench-id` and
`--expected-runtime-id` path now checks the uploaded test task manifest and
runtime, then evaluates the candidate on that exact frozen spec. It is valid
only for the SFT evaluation path and runs a live cost gate before submission.
The league candidate launcher now permits a checkpoint trained on the SFT
dataset spec, while verifying its project, model, committed ownership, and
checkpoint ID. Training and upload commands cannot use this override.

## Stage 1: exploratory guarded shots — completed

The [fallback](https://platform.trajectory.ai/sf-hackathon/models/trn_12007545981f4e06986ac2aa41e1772f)
is terminal `failed` from an internal training error, with exactly 11 valid
optimizer metrics and a deployable last checkpoint at step 11. The shot-only
gate pinned training run `trn_12007545981f4e06986ac2aa41e1772f` and
checkpoint `cpt_c47b96a2-7dfb-4235-b6a6-e3814b05b99d`, and checked their
status and ownership live. The read-only budget command checked their exact
saved request, the posted failed-run bill,
and the posted step-49 shot baseline bill. It allowed at least three times the baseline
evaluation cost and reserves $75 for unsettled charges, $100 for future
evaluations, $150 as a margin, and another $75 for delayed charges from the
cancelled batch-four pilot against the user-reported $1,000 starting credit.
The shot evaluation drew against that $100 reserve. The gate also checked the
prior batch-four SFT run directly because dataset-based SFT runs are absent
from benchmark-run scans.

To reproduce the read-only native audit:

```sh
uv run python physics_v9_audit.py evr_510b48b98d3b45b98d959d870c7dd51a evr_14af5895e7194256881fca890a074b6b \
  --expected-bench-id bm_d49535d145e6476089df3d2bcb9ff03c \
  --expected-baseline-checkpoint cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0 \
  --expected-candidate-checkpoint cpt_c47b96a2-7dfb-4235-b6a6-e3814b05b99d \
  --baseline-training-id trn_6ccf4637e4cf4695a86fa98d10de3278 \
  --candidate-training-id trn_12007545981f4e06986ac2aa41e1772f
```

The reporter confirmed 1,200/1,200 unique native `ENV_DONE` test grades, zero
failed or cancelled rollouts, exact shot and rack hashes, one guarded runtime,
the v6 reward formula, and matching inference settings. Candidate mean reward
was **0.504350** versus **0.504339** for step 49: paired delta **+0.000012**,
95% rack-bootstrap interval **[−0.005893, +0.005571]** across 141 racks.
The candidate had **494 called pots, 120 fouls, and 8 invalid actions** versus
**497, 117, and 9** for step 49. The interval spans zero and the shot outcome
is effectively tied. This checkpoint did not clear the exploratory shot screen.

## Stage 2: 80-game development screen — not run

The step-11 checkpoint did not show a credible shot gain. No 80-game league
evaluation will be submitted for it. The budget gate rejects this failed
run for `league`, and the league launcher also rejects its failed source status.

The frozen 40 post-break racks in both seats remain a development screen for
future eligible candidates. The step-49 baseline won **40/80**, had zero
invalid-shot losses, and made 95 actor fouls. Those historical baseline results
are not evidence about the unevaluated SFT step-11 checkpoint.

## Stage 3: new full-game confirmation before promotion — not run

No new full-game confirmation or direct Claude/GPT comparison will be run for
the failed step-11 SFT checkpoint. Step 49 remains active in the playable game.
The following design applies only to a future candidate that first passes its
own development screen.

Freeze one candidate after the development screen. Build a new evaluation-only
holdout from **at least 50 disjoint post-break racks and 50 disjoint varied
break-start racks**, each played in both seats for both checkpoints: 200 games
per checkpoint, 400 games total. Use fresh
seeds and verify state/geometry disjointness from the v4 SFT train and held-out
sources, physics v9 tests, league v9 tests, and prior full-game gates. The
existing `final_gate_v10` and `break_gate_v11` launchers bind candidates to an
older v10 selection and cannot be reused unchanged for a future SFT candidate.
Copy their guarded game and strict native reporters into a new SFT-specific
immutable spec only after the one candidate is frozen; do not inspect those
new results to choose another SFT checkpoint.

Predeclare the final gate before upload: all paired games must have native
`ENV_DONE` outcomes and zero failed/cancelled rollouts; the 95% paired-rack
bootstrap lower bound for **candidate minus step-49 win/draw match score must
exceed zero** across the full new holdout. Require nonnegative point deltas in
both opening cohorts and both seats, no increase in invalid actor shots, and
no material foul-rate regression. Check break legality, first-break events,
eight-on-break outcomes, and one-shot wins explicitly. An inconclusive
interval means no promotion. Then run guarded, same-protocol direct games
against Claude and GPT to check for a new external-opponent regression before
changing the playable checkpoint.

The current `sft_promotion_budget.py break_pair` gate rejects this failed
step-11 checkpoint. A future candidate would need its own updated budget gate
for a 400-game-total break/post-break pair. The prior estimate reserves at least
three times the $17.37907528 cost observed for 200 medium-reasoning games,
scaled to 400 candidate-plus-baseline games, within the evaluation reserve.
It separately holds $75 for unsettled charges, $75 for the cancelled batch-four
pilot, and a $150 margin.
Before any new spec or games are submitted, replace that floor with a higher
projection if the newly measured task or frozen-opponent usage warrants it.
Posted billing can lag and the Trajectory SDK does not expose the actual credit
wallet or a provider-side dollar cap.

Local verification of this preparation:

```sh
uv run python -m unittest tests.test_physics_v9_spec tests.test_physics_v9_audit \
  tests.test_league_v9_run tests.test_league_v9_report tests.test_sft_promotion_budget -v
```
