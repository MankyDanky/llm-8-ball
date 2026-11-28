# Exploratory hard-state calibration

The first 15×8 private-search24 full-game screen finished 120/120 native games,
with zero invalid actor shots, but only 6/15 starting states had both wins and
losses across distinct valid first shots. It failed the predeclared 8/15
training screen. This separate package probes whether a curriculum drawn from
the six scenario **types** that varied can supply more within-state reward
variation. It has not been submitted to Trajectory and does not train a model.

## Frozen state selection

All physical states come from the decision-v10 **train** split; managed eval
tasks receive a `test` task label solely to run the calibration. No v10 test
state is copied into this selection. The quotas are 3 `broad_open`, 2
`broad_solids`, 2 `last2_solids`, 3 `last2_stripes`, 2 `bih_solids`, and 3
`bih_stripes`: 3 open, 6 solids, 6 stripes; actor seats 8/7. Every state has a
different source rack seed.

Selection used no checkpoint rewards, played actions, or outcome estimates.
Within each scenario, eligible training states were sorted by
`SHA256("hard-cal-v1:<scenario>:<state_sha256>")`; the first states meeting each
predeclared actor-seat quota were selected, skipping reused rack seeds.
Eligibility excluded full rule-state hashes, ball-ID hashes, and unlabeled
geometry hashes found in all 1,200 v10 source test states and every other
workspace JSONL physical dataset. The audit checked 38 other physical files
and 52,050 excluded rows. The chosen IDs and hashes are frozen in
[`selection.json`](selection.json), and staging recomputes the selection and
overlap audit. Only the six scenario labels came from the exploratory result.

## Native game contract and screen

The actor is the step-49 Qwen checkpoint. Every actor turn gets the exact
playable league-v4 table observation and v3 system prompt. It may choose the
full shot JSON: continuous angle, power, side and top spin, elevation, legal
cue placement, called pocket, and safety. Private guarded search24 plays the
other seat. Both use the same guarded physics. The only grade is the terminal
winner, 1 for Qwen and 0 for search24. There is no search advice in the actor
prompt or inference path.

The spec contains 120 uniquely named evaluation tasks, eight per state, with
temperature 1.0 and one native trajectory per task. The 15 train-labeled tasks
are placeholders and must never be used for RL. A successful report requires
all 120 tasks to end `ENV_DONE`, with one winner grade each. It verifies the
source checkpoint, model, inference options, task manifest, uploaded runtime
content hash, every actor prompt and parsed action, every regenerated private
search24 action, each guarded physics transition, and the final winner.

The **go/no-go gate stays 120/120 completed, at most five invalid actor shot
forfeits, and at least 8/15 states with both outcomes across distinct valid
first actions**. This is a preliminary reward-variation screen, not proof
that the first shot caused the outcome or that training will improve play.
If it fails, do not train on this sparse full-game winner reward. If it
passes, a separately costed five-step pilot and independent full-game
confirmation are still required before any long run or model promotion.

## Offline commands

From the workspace root:

```sh
uv run python search_guided_hard_v1_run.py plan
uv run python -m unittest tests.test_search_guided_hard_v1 -v
uv run python search_guided_hard_v1_run.py budget --posted-usd 482.29 --pending-usd 60
```

The sample budget figures are the last recorded posted charges and a
conservative allowance for the prior calibration. Replace both with current
organization charges and **all** unposted/running commitments before any
paid action. The prospective allowance for this 120-game calibration plus
diagnostics is $60, derived as a floor above three times the $17.38/200-game
historical model-played reference; $325 remains reserved against the user's
reported $1,000 starting credit. Trajectory has no verified wallet balance or
provider-side dollar cap in this workflow. The budget command is arithmetic
and has no cloud side effect.

The launcher has no upload, submit, train, or deployment command. If a future
evaluation is created separately, the read-only native report is:

```sh
uv run python search_guided_hard_v1_run.py report \
  --bench-id BENCH_ID --eval-id EVAL_ID \
  --cloud-runtime-hash HASH_FROM_VERIFIED_UPLOAD
```

The report refuses to overwrite an existing result. The frozen local runtime
SHA is `c1705cfb35129e75a392e1eba4e499536bec478cbd251fb361eb3f2c9f0b2af8`;
the task manifest SHA is
`89c778bf7ebd1c497fec4d689cd318cbac20006271b51d4de7c19cccc8ef77c1`.
