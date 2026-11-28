# Fresh-rack full-game promotion gate (offline staging)

This gate is **staged locally and unsubmitted**. The search-guided sparse
reward calibration reached only 6 of 15 states with the required outcome
variation; its threshold was 8. That design therefore has no eligible pilot
checkpoint. Keep this gate dormant until a later, independently screened
candidate exists. The package never trains or deploys a model.

The gate compares one preselected Qwen checkpoint with the playable step-49
checkpoint. Each controls both seats of every identical fresh rack against two
opponents: the exact frozen step-49 deployment and private guarded search24.
The actor receives the unchanged league-v4 observation, including assigned
solid/stripe groups, and emits the unrestricted v3 shot JSON. Its choices can
include continuous aim, power, side/top spin, elevation, legal cue placement,
called ball/pocket, and safety intent. Guarded `Game.play` decides every shot
and winner. The private search suggestions never appear in actor prompts.

## Frozen racks and paired tests

| Stage | Post-break racks | Varied-break racks | Games per checkpoint | Games for both checkpoints |
| --- | ---: | ---: | ---: | ---: |
| Development | 5 | 5 | 40 | 80 |
| Sealed confirmation | 200 | 200 | 1,600 | 3,200 |

Each rack has two actor seats versus each opponent. The four JSONL datasets
are pinned by SHA-256 in `openings.py`. The local overlap audit checked 75,640
previous pool states and found no repeated seed, exact state, or ball geometry.
The packaged runtime SHA-256 is
`21965abbf6156f49da28f07d2a5a0e0c2d60864e86910787221f23af5e57e66e`.
Both checkpoint runs in a stage must use the same uploaded spec, cloud runtime
content hash, model, inference options, opponent setup, and task identities.
The two stages also require the same cloud runtime content hash.

The development report permits a candidate at most ten percentage points
worse against either opponent and at most one additional invalid actor shot
per arm. It is a spending screen, not promotion evidence. The sealed gate
requires all of these predeclared conditions:

1. Candidate direct win rate against step49 is strictly above 50%.
2. Candidate-minus-step49-control win-rate gain against step49 has a paired
   rack bootstrap 95% lower bound strictly above zero.
3. Gain against search24 is nonnegative and its paired 95% lower bound is at
   least minus five percentage points.
4. Invalid actor shots do not increase in either arm, and no opening-kind or
   actor-seat split has a negative point gain in either arm.

The reporter checks every native `ENV_DONE` trajectory and its sole terminal
winner reward. It reconstructs every actor prompt, opponent prompt/action,
parsed full v3 shot, guarded physics event, group assignment, and final
winner. Search24 is regenerated locally; the frozen step49 transcript is
retrieved from its separate trajectory. Shot-limit, physics, search, model,
or incomplete trajectories are ungraded gate failures. The report uses 20,000
fixed-seed bootstrap resamples clustered by rack, averaging both actor seats.
No result is silently skipped.

## Local checks

From the workspace root:

```sh
uv run python -m search_guided_promotion_v1.openings verify
uv run python search_guided_promotion_v1_run.py plan
uv run python -m unittest tests.test_search_guided_promotion_v1 -v
```

`plan` is entirely local. The launcher has no import-time cloud effect.
`select` only reads cloud evidence and freezes a candidate locally. It
re-audits the pilot training, its baseline/candidate 75-state evaluations, and
the independent 60-state paired screen. A failed pilot screen cannot select a
candidate.

## Future cloud sequence (only after a passing candidate exists)

```sh
uv run python search_guided_promotion_v1_run.py select --checkpoint-id cpt_...
uv run python search_guided_promotion_v1_run.py budget --stage dev
uv run python search_guided_promotion_v1_run.py diagnose --diag-index 0
uv run python search_guided_promotion_v1_run.py diagnose --diag-index 1
uv run python search_guided_promotion_v1_run.py diagnose --diag-index 2
uv run python search_guided_promotion_v1_run.py diagnose --diag-index 3
uv run python search_guided_promotion_v1_run.py upload --stage dev
uv run python search_guided_promotion_v1_run.py submit --stage dev --role baseline
uv run python search_guided_promotion_v1_run.py submit --stage dev --role candidate
uv run python search_guided_promotion_v1_run.py report --stage dev
uv run python search_guided_promotion_v1_run.py budget --stage confirm
uv run python search_guided_promotion_v1_run.py upload --stage confirm
uv run python search_guided_promotion_v1_run.py submit --stage confirm --role baseline
uv run python search_guided_promotion_v1_run.py submit --stage confirm --role candidate
uv run python search_guided_promotion_v1_run.py report --stage confirm
```

The four diagnostics use base Qwen because Trajectory diagnostics cannot pin
the candidate; both full eval runs do pin their checkpoint. Every command is
idempotency-keyed where the SDK permits it. Evaluation submissions are
detached on Trajectory. A cloud result is only interpreted after both runs
finish and the native replay report succeeds.

The budget gate reserves $325 against the user's reported $1,000 starting
credits. Development has a $20 full-stage allowance. Confirmation requires
both development bills to post, every frozen-opponent call to have reported
token usage, and the strict development report to pass. It prices all 3,200
confirmation games from the observed development unit cost plus step49
deployment tokens, with a $0.0065 per-game floor and threefold margin. It
also requires the calibration, pilot training, and candidate checkpoint
evaluation bills to post, and checks visible organization specs for other
in-flight jobs. Posted run costs can lag and Trajectory does not expose a
verified wallet balance or a hard dollar stop. The reserve is kept for that
uncertainty; a failed budget gate stops submission.

The final sealed report can justify a later playable checkpoint promotion,
but the launcher itself does not alter the current local bot or deployment.
