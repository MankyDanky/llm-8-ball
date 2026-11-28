# Frozen step-49 one-decision curriculum

This package was uploaded and run in Trajectory as the
[20-step-capped pilot](https://platform.trajectory.ai/sf-hackathon/models/trn_fbef1751165a44ce9f1b6a61fcdc2031).
All 30 cloud diagnostics, the four-task smoke evaluation, and the audited
75-task step-49 baseline passed before launch. It was stopped after 11
completed steps: 75-task validation fell from 0.425067 at step zero to
0.423733 at step five and 0.421333 at step ten. The committed checkpoints
remain available; none has passed a fresh full-game promotion gate. The spec reuses the immutable
`decision_v10` 750-train/75-development pilot selection and source hashes.

The trainable actor sees the exact `league_v4.harness.observation` and returns
one full-control v3 shot: continuous angle, power, side/top spin, elevation,
cue placement where legal, called ball and pocket, or safety. The first shot
and all later shots use the same guarded `Game.play` physics and rules as the
playable interface. After the first shot, the frozen step-49 deployment plays
**both seats** and receives a fresh v4 observation on every turn. Its API key
enters through the `POOL_MATCH_ORG_KEY` organization secret. The frozen calls
use a separate trajectory that is closed after each task.

The grade is 90% completed continuation outcome plus 10% immediate shot
quality; an actor foul receives zero. An invalid actor shot is a scored loss.
An invalid frozen shot forfeits whichever side was shooting, matching the
full-game league rule. A failed deployment request, truncated reply, physics
fault, or continuation without a winner after 79 follow-up shots is an
ungraded ERROR. There is no physics-search fallback. A trainable actor
truncation is TRUNCATION. The 79 follow-up cap plus the actor's first shot
equals the existing 80-shot full-game allowance, though this spec does not
convert a capped game into the full-game benchmark's draw reward.

This is a training curriculum, not a promotion gate. The staged cloud
calibration and same-spec step-49 baseline audited native endings before
training. The native reward
explanation records the frozen call count, reported input/output tokens,
elapsed deployment time, and invalid-shot forfeits. The separate frozen
deployment calls may not appear in the managed actor run's posted charge.
The launcher therefore requires posted smoke billing and complete frozen
token usage before it budgets broader work with a threefold multiplier and
$325 in retained reserves. This is an arithmetic gate, not a provider dollar
limit or a verified wallet balance. A candidate needs fresh full-game
evaluation for promotion.

The idempotent launcher uses this order:

```sh
uv run python decision_v11_run.py plan
uv run python decision_v11_run.py upload
uv run python decision_v11_run.py diagnose
uv run python decision_v11_run.py smoke
uv run python decision_v11_run.py cost-gate
uv run python decision_v11_run.py diagnose --all
uv run python decision_v11_run.py baseline
uv run python decision_v11_run.py train
```

`diagnose` covers four scenarios and both actor seats. `smoke` evaluates four
development tasks. The cost gate blocks the other 26 diagnostics and the
75-task baseline until the four-case diagnostics and smoke have clean native
grades and billing has posted. Training is hard-capped at 20 optimizer steps
and also requires all 30 diagnostics plus the full baseline. The `status`
command is read-only; repeated submissions reuse saved operation receipts.

Local verification:

```sh
uv run python -m unittest tests.test_decision_v11 -v
uv run python -m unittest tests.test_decision_v11_run -v
```
