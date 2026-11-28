# One-decision pool curriculum (offline prototype)

This package has **not** been uploaded to Trajectory or used for training.
`decision_v10_run.py plan` is offline; only explicit `upload`, `diagnose`,
`baseline`, `train`, and `checkpoint-eval` commands submit cloud work. The
launcher pins the `sf-hackathon` project, Qwen3.6-35B-A3B, the playable
step-49 source checkpoint, and a 20-optimizer-step ceiling.

## Training contract

The actor receives the playable league-v4 observation and returns **one**
full-control v3 shot. It may choose any valid angle, power, side spin, top
spin, elevation, cue position with ball in hand, called ball and pocket, or
safety. Every shot uses the same guarded Pooltool `Game.play` transition as
the playable interface. Only the first shot is attached to the trainable
policy; a deterministic local search controls both seats afterward. The
search allows up to 24 guarded simulations per follow-up shot and 40 follow-up
shots per game.

The reward is `0.90 × completed continuation outcome + 0.10 × immediate
result`; a physical foul gets zero. A legal called pot followed by a loss gets
0.10, while a legal safety followed by a win gets 0.925. Malformed actor JSON
is a scored zero, matching the playable invalid-shot forfeit. Physics faults
or a 40-shot cap end with native `ERROR` and no reward; they are never
silently counted as bad actor shots.

This local fixed policy is a weak value surrogate. On an earlier 75-state
selection, changing search-8 to search-24 flipped the eventual winner in
27/75 tasks. That sensitivity means its 90% outcome component **must not** be
treated as a calibrated match-win estimate. A separate frozen step-49
continuation spec with a small cloud cost/latency probe is the preferred next
experiment before paid training. Full-game matches remain the promotion test.

## Frozen dataset

`pilot_selection.json` maps 750 train tasks and 75 development tasks to
physical states reached in `physics_v6/tasks.jsonl`. The source file hashes
are pinned; staging fails if either source file changes. There are 15
interleaved scenarios with 50 train and five development tasks each. The
source-prefix selection was rejected because the first 75 development rows
covered only 16 source racks and skewed group and seat assignments.

The frozen selection instead has 700 non-break training states from **700
distinct varied source racks**, with exactly 350 from each actor seat. The 70
non-break development states come from **70 distinct source racks**, with two
or three from each seat per stratum and a 30/30 balance of assigned group
orders. Five and 50 break tasks use fresh playable varied racks, giving 75
development and 750 training tables. Break seed namespaces are 1,900,000,000
and 1,800,000,000 respectively. A task's `source_id` records its selected
materialized row; its public `id` is its pilot task ID. This development set
is not a sealed promotion gate.

The selection was created with deterministic seed matching for train and a
binary optimization for development, requiring one non-break state per rack,
five states per stratum, and 2–3 development states per seat in each stratum.
Hard-position rows with open groups were excluded. `pilot_selection.json` is
the immutable authority once uploaded; changing it creates a new runtime
digest and requires a new spec.

The final physical geometry audit found 750/750 distinct training tables and
75/75 distinct development tables, with zero train/development overlap and
zero overlap with the v10 final, v11 break, v11 direct, and v12 replication
opening files (100, 100, 50, and 400 tables respectively).

## Local gates and planned cloud sequence

```sh
uv run python -m unittest tests.test_decision_v10 tests.test_decision_v10_run -v
uv run python decision_v10_run.py plan
```

The launch sequence is `upload`, `diagnose --all`, `baseline`, `train`, then
`checkpoint-eval` for a committed pilot checkpoint. The 30 diagnostics cover
all 15 scenarios in **both** splits; `diagnose --all` persists receipts and
resumes after a concurrency 429. The baseline must complete and pass a strict
75/75 native `ENV_DONE` audit on the exact uploaded spec before training can
start. Validation also uses all 75 development tasks every five steps.

At 20 steps, batch 4 and group 8 imply roughly 640 sampled training tasks,
plus validation. The launcher's **$35** allowance uses $1.40 per optimizer
step plus $7 for diagnostics and evaluations, versus the prior 100-step
full-game run's posted $0.924/step. It is a planning allowance, not a cloud
cost cap or verified wallet balance. Simulator performance, model inference,
cloud startup, and billing must be measured on the actual spec before any
longer stage.

An offline sweep of the frozen 75 development tasks using search-24 for the
actor and follow-ups reached 75/75 `ENV_DONE` results with zero caps or
errors. Whole-task local wall time averaged 0.363 seconds (maximum 1.191
seconds). Its 44/75 actor wins reflect only this fixed local search policy,
not the trained checkpoint or human opponent skill.
