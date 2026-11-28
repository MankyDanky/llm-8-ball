# V19 complete-game checkpoint gate

The evaluation uses the playable `Game(shot_spec="v3")`, the exact
`physics_v3.schema.parse_shot` path in `league_v4.harness.play_episode`, and
guarded Pooltool physics. The candidate receives prompt-v14. The playable
step-49 checkpoint receives its live league-v4 prompt. The optional training
parent receives prompt-v14, matching its own live interface. Every opponent
uses 4096 output tokens, temperature zero, top-p one, and thinking off.

`openings_dev.jsonl` has eight fresh racks played in both seats (16 games per
opponent). `openings_confirm.jsonl` has 50 other racks played in both seats
(100 games per opponent). The fixture hashes and disjointness checks are in
`openings.py`. Confirmation fixtures are packaged only after the development
screen passes. No training or shot-selection process sees these fixtures.

## Selection and execution

```sh
uv run python -m v19_full_game_eval_run plan
# After v19 finishes and steps 0/5/10/15/20 all validate:
uv run python -m v19_full_game_eval_run select
uv run python -m v19_full_game_eval_run upload-dev --paid
uv run python -m v19_full_game_eval_run submit-dev --paid
# After the detached eval completes:
uv run python -m v19_full_game_eval_run report-dev
# Only after the development screen passes:
uv run python -m v19_full_game_eval_run upload-confirm --paid
uv run python -m v19_full_game_eval_run submit-confirm --paid
uv run python -m v19_full_game_eval_run report-confirm
```

Selection requires all five native 72-state held-out validation rounds to
finish with zero failed/cancelled samples. Among deployable checkpoints at
5/10/15/20 it chooses the highest held-out mean reward; within 0.01 it chooses
the earliest step. Step 0 is reported as the baseline. The candidate is frozen
before any complete-game result is read. Development requires at least parity
with playable step49, at most one invalid action, and a foul rate no more than
five percentage points higher. Confirmation requires a paired-rack lower 95%
bootstrap bound above parity and score at least 55% versus step49, at least
60% versus search8, both seats and opening types at parity or better, and no
foul or invalid-action regression versus the live model. The native report
replays every model transcript through guarded physics before scoring.

## Direct comparison to the training parent

The pilot-v14 training parent is a checkpoint, not an existing test deployment.
Once a candidate is selected, create an isolated test deployment of the pinned
parent and run it on the same development and confirmation racks:

```sh
uv run python -m v19_full_game_eval_run deploy-parent --paid
uv run python -m v19_full_game_eval_run status-parent
uv run python -m v19_full_game_eval_run upload-parent-dev --paid
uv run python -m v19_full_game_eval_run submit-parent-dev --paid
uv run python -m v19_full_game_eval_run report-parent-dev
uv run python -m v19_full_game_eval_run upload-parent-confirm --paid
uv run python -m v19_full_game_eval_run submit-parent-confirm --paid
uv run python -m v19_full_game_eval_run report-parent-confirm
# After every submitted parent eval is terminal and its report is saved:
uv run python -m v19_full_game_eval_run undeploy-parent --paid
```

Wait for `status-parent` to show `DEPLOYED` before uploading parent tasks.
The direct parent confirmation requires at least 55% score, paired-rack lower
95% bound above parity, both seats/openings at parity, and no invalid-action
or foul-rate regression. This is the claim-bearing test for improvement over
the actual training parent; step49 and search8 alone cannot establish it.
The cleanup command refuses to remove the isolated parent deployment while
any parent evaluation is still running.

## Cost and external AIs

The padded projection is 4.39 credits for the 16-game step49 development
screen and 54.84 for 200 step49/search8 confirmation games, plus image upload
caps of two credits each. The optional direct parent adds about 31.81 credits
for 116 games, plus a separate isolated test deployment and image uploads.
The launcher checks posted bills against stage caps before each paid call.
These are planning limits, not provider-side automatic stops.

Claude/GPT matches should be a separate sealed gate after complete-game model
strength is established. Use a new disjoint paired rack cohort, the same
`Game.play`/v3 parser, equal 4096-token shot cap and deterministic decoding,
and each provider's own recorded model/version. Report wins, draws, fouls,
invalid actions, and paired-rack confidence intervals separately by provider.
Their inference costs require a separate quote and cap; no external AI calls
are part of this checkpoint gate.
