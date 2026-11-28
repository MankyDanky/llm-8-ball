# Private search24 full-game RL prototype

This is an **unsubmitted prototype** with a guarded calibration launcher. It
keeps the exact playable league-v4 actor
observation and full v3 shot JSON on every model turn. The 24-simulation
guarded search policy plays the other seat privately; the actor never sees
its suggested shot or candidate list. Search is therefore an opponent and
source of game-level challenge, not a behavior-cloning target or an inference
dependency. The final playable model can use the existing one-shot interface.

## What the staged code does

Each task restores one of the immutable decision-v10 states: 750 training
states and 75 test states, selected across 15 scenarios with diverse source
racks, seats, groups, and break geometry. The training spec includes only
test IDs 0–14 for exploratory validation. The held-out spec includes all 75;
IDs 15–74 are reserved for independent checkpoint comparison. The source
hashes are checked by the inherited packaging step. None of these physical
states or seed namespaces match the 100 fresh openings in the earlier
search-teacher game gate.

The actor controls one seat for the rest of the game. Every turn uses the
existing system prompt plus the league-v4 observation, with no teacher
advice. Its output is parsed by the unrestricted v3 shot schema and played
through guarded Game.play. Search24 uses the same transition. The only
training reward is 1 for a completed win and 0 for a completed loss.
Malformed actor JSON is a scored forfeit. A search failure, physics error,
truncation, or no winner by 80 shots is ungraded; these must be audited as
failures before training. The explanation retains every played event,
group assignment, fouls, called pots, and terminal winner for native replay.

The earlier [search-teacher game report](../search_teacher_gate_v1_report.json)
found search24 won 136/200 against step-49 Qwen on separate fresh paired
racks, with both opening cohorts and both seats favorable. That supports it
as a challenging opponent, not as an exact-action expert. In the frozen
decision-v10 source states, local search24 generated parseable guarded
initial shots on all 750 train and 75 test states; 72/825 were fouls, 620/825
were called pots, and it never chose a safety. A local scripted regression
with search8 in the actor seat completed 15 training and 75 test games
without caps or errors. These scripted results are software checks, not
Qwen performance estimates.

## Why this reward

A private teacher's fixed shot or value baseline is constant for all Qwen
rollouts from one state, so subtracting it from a grouped GSPO reward cannot
create within-state ranking signal. Exact shot matching would favor
search24's zero-spin, zero-elevation, direct-pot style and suppress
unrestricted safeties. Its one-shot continuation value is also sensitive:
changing search budget from 8 to 24 flipped 27/75 fixed-state winners in the
earlier test. Full-game win against search24 is an action-dependent,
rule-aligned objective with no imitation and no search assistance at
inference. It is sparse and may still fail the reward-variation screen.

## Stop/go before cloud training

The separate [calibration launcher](../search_guided_v1_calibrate.py) pins the
step-49 checkpoint, Qwen model, project, staged runtime hash, exact manifest,
cloud runtime content hash, full-game options, and task selection. It defines
120 distinct test tasks, eight per exploratory state, so task sampling cannot
silently omit a repeat. The five representative managed diagnostics cover
break, open, assigned-group, ball-in-hand, and endgame states. Diagnostics use
base Qwen because Trajectory's diagnostic API cannot pin a checkpoint; the
subsequent managed evaluation pins step49. Each diagnostic must show a played
guarded actor shot, native ending, and no infrastructure fault.

Next, evaluate source step49 at temperature 1.0 for eight independent
rollouts on each of test IDs 0–14. Require 120/120 native ENV_DONE, zero
physics/search/cap failures, at most five invalid actor shots, and at least
8/15 states with both wins and losses across distinct valid actor actions.
If that screen fails, **do not train** this sparse-reward design. If it
passes, obtain a 75-state same-spec step49 baseline, then consider a GSPO
pilot capped at five optimizer steps, batch size 2, group size 4, concurrency
12, learning rate 1e-5, with only IDs 0–14 in validation. Audit every
attempted rollout and optimizer metric. Continue only if all graded
rollouts are native, at least ten non-flat groups were used, at least 20% of
completed groups contributed updates, and at least three sampling windows
had used groups.

Evaluate any committed checkpoint on the same 75-state held-out spec and
compare **only IDs 15–74** for the independent decision screen. Require at
least five percentage points more wins, a positive paired 95% bootstrap
lower bound, and no increase in invalid shots. A separate newly versioned
fresh-rack full-game gate must then compare candidate with step49 against
both step49 and search24 opponents in both seats. Do not reuse v13/v14
two-probe gates or promote from training/validation reward alone.

## Cost envelope

The 200-game teacher gate posted $0.4905 in managed charges and estimated
$0.7173 in Qwen deployment tokens, about $0.0060 per game combined. The
scripted midgame regression averaged 3.7 actor calls per game, versus 5.7
in the teacher gate. A five-step pilot has 40 nominal training rollouts, but
the earlier flat-reward v11 run sampled 742 trajectories in its first six
windows. **Budget at least 1,113 training rollouts**, plus 120 calibration,
75 baseline, 30 validation, 75 checkpoint evaluation, and representative
diagnostics. At the teacher-gate unit cost, threefold rollout allowance is
roughly $26; five optimizer steps prorated from the prior $92.40/100-step
run add about $14 after a threefold multiplier. The **$60 calibration
allowance** is conservative relative to a separately posted $17.38 reference
for 200 model-played games: three times that per-game reference for 120
calibration games is about $31.28. The allowance also covers the five
diagnostics. It is a planning estimate, not a provider cap. A later
**training pilot** needs a separate same-spec smoke-based projection before
submission; do not reuse the $60 calibration allowance as its cost gate.
Require current posted organization charges + the relevant projection + a
$325 reserve to fit under the user's stated $1,000 starting credits, with no
running unpriced jobs. Trajectory does not expose a verified wallet balance
or provider dollar stop; five optimizer steps do not hard-cap over-sampled
rollouts.

## Offline calibration package

From the workspace root, `plan` makes no cloud resource. The other commands
are separate, explicit actions; only `diagnose`, `upload`, and `submit` create
cloud resources. The five diagnostics, pinned spec upload, and 120-game
evaluation were submitted on 2026-11-26; their IDs are recorded below.

    uv run python search_guided_v1_calibrate.py plan
    uv run python search_guided_v1_calibrate.py budget
    uv run python search_guided_v1_calibrate.py diagnose
    uv run python search_guided_v1_calibrate.py status
    uv run python search_guided_v1_calibrate.py upload
    uv run python search_guided_v1_calibrate.py submit
    uv run python search_guided_v1_calibrate.py status
    uv run python search_guided_v1_calibrate.py report

`report` requires all 120 unique native trajectories to end ENV_DONE, exact
step49 and temperature 1.0 run identity, and one winner grade per task. It
replays every actor prompt and move, regenerates every private search24 shot,
and replays guarded physics before measuring valid-action reward variation.
The `$60` calibration allowance is a planning floor, not a provider cap; the
read-only budget gate also reserves `$325` from the stated `$1,000` starting
credit. Posted billing can lag and does not expose diagnostic charges reliably;
inspect any other in-flight organization runs before paid submission. The
five-step training pilot still needs its own launcher and same-spec cost gate
after this calibration screen passes.

The five native diagnostics completed and passed the replay gate. The
[uploaded calibration spec](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_51084112e9c3440b83ebd92bdd0f1ef9)
has cloud runtime content hash
`9bd66ae06f21ed7fe4e5f3c05578e3f6cdb62cc5f79cf83c4395a352e2b52c3f`.
The [120-game calibration evaluation](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_a39d358f39964005bb8c73d4c0692974/trajectories)
completed with 120/120 native `ENV_DONE` games and zero failed or cancelled
rollouts. The [strict replay report](../search_guided_v1_calibration_report.json)
verified every model prompt and shot, every private search24 shot, the guarded
physics transition, and the winner. Step49 won 56/120 games with zero invalid
shots. Only **6/15** starting states showed different outcomes from distinct
valid first actions, below the predeclared **8/15** threshold. The training
screen failed; **do not submit the staged pilot on this spec**. At submission,
posted organization charges were $482.29; the $60 calibration allowance and
$325 reserve passed the reported $1,000 credit arithmetic gate. Posted costs
can lag the completed evaluation.

## Local check

From the workspace root, run:

    uv run python -m unittest tests.test_search_guided_v1 tests.test_search_guided_calibration -v

This checks actor-prompt parity, train/test IDs, a scored invalid action,
guarded played games, an isolated staged runtime, the 120-task manifest,
private search replay, strict native reward checks, and the local budget
arithmetic. It does not validate a managed Trajectory run or train a model.
