# Sealed final full-game holdout

This is a **final evaluation only** benchmark for a single checkpoint chosen
using the older 40-opening league development set. It contains 100 fresh
post-break openings, seeds `1,100,000,000` through `1,100,000,099`, with the
learner in both seats: 200 games against the same frozen step-49 deployment.
There are no train tasks. Do not use these openings for training, repeated
checkpoint selection, or internal validation.

`openings.jsonl` was generated with the existing
`match_cloud_v4.snapshots.generate_snapshot` legal-break generator. Its frozen
SHA-256 is `499257f9205fd99c44075870f630e66c2effda6fdce38e2b94803637156a35f5`.
The loader verifies 100 ordered seeds, legal post-break states, unique state
and physical geometry, and that the eight and cue survived the break. The
local audit rejects any seed, state, or geometry overlap with all 540 v4–v9
league openings and the 50 earlier direct-match snapshots.

`packaging.stage_runtime` starts from the pinned v8 guarded Pooltool runtime,
then replaces only the v4 opening loader/data and adds the final harness. It
pins the v3 prompt, schema, planner, v4 game loop and opponent, and v8 guard
source hashes so a later live-file edit cannot silently change the gate.
The existing v4 game loop applies the unchanged full-control v3 shot parser
and 8-ball rules. Its native reward is 92% outcome plus 8% mean shot quality;
**win count and paired win-rate difference are the decision measures**;
match score is also reported so shot-limit draws remain visible.

Before any cloud upload, run:

```sh
uv run python -m final_gate_v10.openings verify
uv run python -m unittest tests.test_final_gate_v10 tests.test_final_gate_v10_run -v
uv run python final_gate_v10_run.py plan
```

The idempotent launcher records upload receipts and evaluation keys. It
requires the exact `sf-hackathon` project, a ready 200-task spec, native
diagnostics in both seats, the verified playable step-49 source run, and a
single committed candidate frozen **before the baseline evaluation**. Its
`plan` command is local; the following commands make cloud submissions and
should be run only after coordinating evaluation slots:

```sh
uv run python final_gate_v10_run.py upload
uv run python final_gate_v10_run.py diagnose --seat 0
uv run python final_gate_v10_run.py diagnose --seat 1
uv run python final_gate_v10_run.py baseline --candidate-training-id trn_... --candidate-checkpoint-id cpt_...
uv run python final_gate_v10_run.py candidate
```

Both evaluations use the *same uploaded spec* and v8 zero-temperature
inference settings. The final reporter makes no writes or submissions:

```sh
uv run python -m final_gate_v10.report evr_step49 evr_candidate
```

The reporter requires 200 distinct native `ENV_DONE` games per run, zero
failed/cancelled rollouts, the exact opening and seat identities, native
reward and outcome explanations, the frozen opponent, step-49 baseline
checkpoint, identical spec/runtime/model/options, and the full paired task
set. It reports wins, draws, fouls, invalid-shot losses, shot-limit draws,
and 100-opening paired bootstrap 95% intervals for win rate and match score.
A final positive game gain
still needs guarded direct Claude/GPT checks before changing the playable bot.
