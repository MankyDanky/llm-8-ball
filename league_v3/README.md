# Full-game league stage

This is a **later training stage** for a shot-trained checkpoint. The
[frozen-opponent spec](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_c90d59f4007948e587446aefa8356e24)
is uploaded and ready; league training has not started. Every trajectory
contains one complete 8-ball game, up to 80 shots, with exactly one trainable player. The other player is a fixed
physics-search policy or a frozen deployed checkpoint. Paired task IDs use the
same rack with the trainable player in opposite seats; train and test use
disjoint rack seeds.

Both seats use `physics_v3.prompt` and `physics_v3.schema`. The browser game's
`Game.play` performs every state transition and uses the same `pooltool`
simulation, groups, fouls, called pockets and 8-ball ending. Every actor shot
can set the complete continuous physical controls. A regular shot can call a
ball and pocket or select a safety.

The reward is `0.92 * match_outcome + 0.08 * mean_actor_shot_quality`, where
match outcome is win=1, draw at the 80-shot cap=0.5, loss=0. All wins outrank
all draws, and all draws outrank all losses. The quality term is computed from
the actual game event and ignores opponent moves. Invalid actor JSON loses;
actor truncation ends as `TRUNCATION`. Opponent service truncation ends as
`ERROR`, so a broken deployment does not create free wins.

To build a compact context, call `league_v3.packaging.stage_runtime(path)` and
use `league_v3.spec.build_spec(...)` with that path as the upload root. The spec
builder enforces paired seats and creates no remote resources. Task commands
take `--episode-id N --split train|test --opponent physics|frozen`.
For a frozen opponent, also supply `--deployment-id dpy_...` and a Trajectory
secret exposed as `POOL_MATCH_ORG_KEY`. Each frozen opponent match
uses its own API client and trajectory, separate from the learner's `policy`
trajectory. Set `max_turns_per_trajectory >= 80`, an output-token trajectory
budget large enough for up to 80 learner moves, and a timeout covering the
physics search and model calls. Validate a small diagnostic and baseline before
launching training.

This stage is potentially expensive. A rack may hit the 80-shot cap before
either side can pot the 8, giving a draw with weak learning signal. Use it only
after a shot-level policy reliably makes called pots. Freeze an opponent
checkpoint for each run, evaluate win rate on held-out racks, and replace the
opponent with a stronger checkpoint in a later stage if results warrant it.

## Local launcher and rollout budget

`league_v3_run.py` stages an immutable build context for each launch and
records source hashes, task settings, run IDs and idempotency keys in a local
state file. A changed physics file, opponent, seat-pair count or search budget
requires a new spec upload. It checks the authenticated organization is
`sf-hackathon`. Nothing is uploaded by the offline `plan` command.

```sh
.venv/bin/python league_v3_run.py plan --steps 10
.venv/bin/python league_v3_run.py diagnose --episode-id 0 --model 27b
.venv/bin/python league_v3_run.py diagnose --episode-id 1 --model 27b
.venv/bin/python league_v3_run.py upload
.venv/bin/python league_v3_run.py baseline --source-training-id trn_SHOT --source-checkpoint-id cpt_SELECTED --model 27b
.venv/bin/python league_v3_run.py train --source-training-id trn_SHOT --source-checkpoint-id cpt_SELECTED --model 27b --steps 10
.venv/bin/python league_v3_run.py checkpoint-eval --training-id trn_LEAGUE --model 27b
```

Run diagnostics for both learner seats, then wait for the held-out baseline
to complete before training. Diagnostics use the **base model** because the
SDK diagnostic helper does not accept a parent checkpoint; the baseline uses
the selected committed, deployable shot-trained checkpoint. An explicit ID can
come from a succeeded, running, or cancelled source run. Omit the ID only when
the source run succeeded, to use its latest deployable checkpoint. Training
loads that checkpoint's weights with a fresh optimizer and league dataset.
The launcher demands a complete, failure-free baseline and reuses existing runs when the same
settings are submitted again. The default spec has 1,000 train games and 80
held-out games, paired across seats; the default pilot is 4 tasks × 4 samples
per optimizer step with validation every 10 steps on 4 games.

The default 27B token-cost estimate for a 10-step pilot is about **$14** if
games average 20 learner calls with 2,000 input and 150 output tokens each and
the trainer attempts 1.5 times the minimum sample count. An 80-call stress
case with 3,000 input, 512 output tokens and 2× oversampling is about **$156**
for the same pilot and its baseline. These are catalog-rate examples, not a
spend cap; sandbox/compute and a frozen opponent's calls can add charges.
Use `plan` with measured token and game lengths, then check `costs` and a
short pilot before committing a longer run. The default output budget covers
80 learner calls at 512 tokens each, and the 200-turn/7,200-second caps cover
the full 80-shot game. A frozen-opponent spec references the existing
`POOL_MATCH_ORG_KEY` organization secret and requires the selected
deployment ID; the launcher neither creates nor prints secrets.

Both frozen-opponent managed diagnostics completed with native `ENV_DONE`,
one scored game each and no failed tasks: [learner seat 0](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_8f0b14f1ab744db9985822c82e73e4c3/trajectories)
and [learner seat 1](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_3a2a5d977a7346f3a5452c61f27529f3/trajectories).
The base learner lost both games to the trained step-25 frozen opponent. The
spec is ready with no missing secrets or unready images. These diagnostics
verify the full-game cloud path, not the strength of a future league checkpoint.
