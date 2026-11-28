# Search teacher game gate

This is a **test-only** Trajectory spec for the playable step-49 Qwen checkpoint
against `GuardedSearchOpponent(24)`. It is a prerequisite for calling guarded
search an expert data source. Nothing here trains or deploys a model.

The gate has 100 frozen, seed-diverse physical openings: 50 legal post-break
states and 50 physically varied break racks. Every opening is played twice with
Qwen in each seat, for 200 native full games. The opening seeds, state hashes,
and geometry hashes are disjoint from 74,000+ existing local dataset rows. The
same `Game.play` guarded Pooltool transition and `league_v4` observation used
by the playable game determine turns, group assignment, fouls, called pots,
8-ball outcomes, and winner. Qwen gets the unrestricted v3 shot fields:
angle, power, side and top spin, elevation, cue placement when allowed, and
ball and pocket calls. The fixed search opponent happens to propose zero-spin
shots; this does not restrict Qwen's action space.

## Offline and managed commands

Run from the repository root with the project `uv` environment:

```sh
uv run python search_teacher_gate_v1_run.py check
uv run python search_teacher_gate_v1_run.py diagnose
uv run python search_teacher_gate_v1_run.py status
uv run python search_teacher_gate_v1_run.py upload
uv run python search_teacher_gate_v1_run.py budget
uv run python search_teacher_gate_v1_run.py submit
uv run python search_teacher_gate_v1_run.py status
uv run python search_teacher_gate_v1_run.py report
```

`check` stages and hashes the cloud runtime locally, audits the 100 openings,
and makes no cloud request. `diagnose` submits four one-game Qwen base-model
runtime checks (two opening types × two seats). It may be rerun safely after a
transient client failure, except if a diagnostic submission receipt was lost;
the launcher then stops for manual reconciliation. `upload` requires all four
diagnostics to have `ENV_DONE` and native game rewards. The diagnostics check
the container and game protocol; the 200-game eval tests the step-49 checkpoint.
`budget` reads posted billing without creating work. `submit` repeats that
budget gate and starts exactly
one 200-game evaluation of checkpoint
`cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0`; it does not wait for games to
finish. The evaluation uses a stable idempotency key. `report` requires every
game to have an `ENV_DONE` trajectory, unique task and trajectory, matching
native reward component, correct frozen opening, and coherent terminal outcome.
It saves `search_teacher_gate_v1_report.json`.

The managed evaluation is detached on Trajectory; closing the laptop after
`submit` returns does not stop its cloud tasks.

## Predeclared decision gate

Treat search as a full-game teacher only if all 200 games have native grades,
both opening cohorts individually give search a match score above 0.5, and
each cohort's paired-rack bootstrap 95% lower bound is above 0.5. Require no
physics or harness errors, at most five invalid Qwen shots or one-shot games
across all 200 games, and a search match score above 0.5 with Qwen in each
seat. Inspect Qwen/search fouls, legal called pots, and 8-ball endings.
If only immediate-shot comparisons favor search, use it as a tactical candidate
generator and keep long-horizon strategy out of teacher labels.

## Cost control

This 200-game Qwen-only eval is estimated at **$5–$25** using prior 200-game
Claude/GPT plus Qwen matches ($17.38 currently posted) as the closest reference.
That is an estimate, not a hard cap: the call count and input size depend on
game length, and Trajectory sandbox charges apply. The launcher reads current
posted organization spend, then projects the larger of (a) three times the
current posted cost of the two historical 100-game matches, floored at
$17.37907528, and (b) three times the largest
posted diagnostic game's cost times 200. It requires the projection plus a
$325 reserve to fit under the user's $1000 credit ceiling. The prior posted
spend was $480.73 at the offline audit. Trajectory's run-cost endpoint did not
show completed diagnostic IDs, so the historical floor currently drives the
projection; `posted_diagnostic_games: 0` does not mean diagnostics were free.
Billing lag and running work are outside this calculation; inspect pending
runs at launch.

## Offline evidence

The packaged runtime imported all 100 openings and guarded physics. Four
scripted native games using an 8-simulation search policy in Qwen's seat
covered both cohorts and seats and ended with native 8-ball outcomes
(10–17 shots, 0.47–0.84 seconds each). A 200-game scripted regression using
the same packaged runtime completed in 128 seconds with 200 native 8-ball
endings and no harness errors. Search24 beat scripted search8 129–71, with
post-break 62–38 and varied-break 67–33. The full native audit is in
`local_scripted_report.json`; this is a software/opponent-strength check,
not a performance estimate for trained Qwen.
