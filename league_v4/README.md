# Post-break full-game training stage

This stage trains one Qwen seat against a fixed opponent in complete 8-ball
games. It starts from **500 train and 40 held-out, distinct legal post-break
states**. Each state is played twice with the learner and opponent swapping who
acts first. The states come from neutral, physically simulated breaks and are
frozen in `openings.jsonl`; the worker checks their hashes. The states are
disjoint from the 50 openings used in `match_cloud_v4/` opponent evaluations.
Starting after the break prevents a single repeatable 8-on-break shot from
dominating training.

The learner chooses the same angle, power, spin, elevation, cue-ball placement,
called ball and pocket, or safety as in the playable game. `Game.play` applies
the same six-pocket Pooltool physics, group assignment, fouls and endings. The
frozen opponent is a separately deployed Qwen checkpoint or a bounded physics
search policy. The primary reward is `0.92 × game outcome + 0.08 × mean learner
shot quality`; win=1, draw=0.5, loss=0. Every win outranks every draw, and every
draw outranks every loss. Invalid actor JSON loses; truncation and opponent
service failures are ungraded rather than awarded as wins.

`league_v4_run.py` is idempotent and validates the organization, spec version,
exact source checkpoint, both-seat diagnostics and complete 80-game baseline
before training. It can use a checkpoint from a still-running shot-training
run when given an explicit checkpoint ID. The default trainable model is
Qwen3.6-35B-A3B. A new source or frozen opponent requires its own baseline and,
when the opponent changes, a new spec upload.

```sh
uv run python -m league_v4.openings
uv run python league_v4_run.py plan --model 35b --steps 10
uv run python league_v4_run.py diagnose --episode-id 0 --model 35b --opponent frozen --deployment-id dpy_...
uv run python league_v4_run.py diagnose --episode-id 1 --model 35b --opponent frozen --deployment-id dpy_...
uv run python league_v4_run.py upload --opponent frozen --deployment-id dpy_...
uv run python league_v4_run.py baseline --model 35b --opponent frozen --deployment-id dpy_... --source-training-id trn_... --source-checkpoint-id cpt_...
uv run python league_v4_run.py train --model 35b --opponent frozen --deployment-id dpy_... --source-training-id trn_... --source-checkpoint-id cpt_... --steps 10
```

To extend a succeeded league run on this exact spec after auditing its held-out
checkpoint evaluation, pass that league run as `--source-training-id` and use
`--resume-training-state`. The new `--steps` count adds optimizer steps while
retaining the optimizer and learning-rate schedule. A new shot-trained source
or changed opponent starts with fresh training state.

Use the **same task counts, opponent and token settings** for diagnostics,
upload, baseline and training. Inspect the managed pilot's actual bill and
full-game reward variation before scaling. The frozen deployment uses the
existing `POOL_MATCH_ORG_KEY` organization secret, which the launcher never
prints or creates. The v4 spec is uploaded, both managed seat diagnostics
passed, and two 80-game baselines completed with zero failed rollouts. The
[10-step league pilot](https://platform.trajectory.ai/sf-hackathon/models/trn_849bc86951644e9d8990fb42e0528acc)
starts from the playable step-49 checkpoint and is running in Trajectory.
