# Search24 full-game five-step pilot (offline staging)

This package is **staged but unsubmitted and currently blocked**. The completed
[120-game native calibration](../search_guided_v1_calibration_report.json)
found action-dependent outcome variation in only **6/15** states, below the
predeclared **8/15** gate. Its launcher rejects this result. Do not run the
paid pilot commands for this state mix.

It reuses the uploaded calibration
runtime byte for byte (`d4e081512a8d2bcb05d939540ea873327988d3490be659f5c8a9a5f885152fc9`).
The Qwen actor still receives the playable league-v4 observation and returns
an unrestricted v3 shot on every turn. Guarded search24 privately controls
the other seat. No search suggestion is included in the actor prompt or
required at inference.

The training manifest contains 750 immutable decision-v10 training states
and only test IDs 0–14 for exploratory validation. A separate held-out
manifest contains all 75 test IDs. The 60 states at IDs 15–74 are excluded
from training and pilot validation and are the independent checkpoint screen.
The baseline and candidate must both use the exact same uploaded held-out
`bench_id`, reward, temperature 1.0, and full-game options.

## Cloud gate and commands

The [launcher](../search_guided_v1_pilot.py) has explicit commands. `plan` is
entirely local; `budget`, `status`, and reports only read cloud resources.
Only `upload`, `smoke`, `baseline`, `pilot`, and `checkpoint-eval` submit paid
work. **None of those five commands has been run.**

    uv run python search_guided_v1_pilot.py plan
    uv run python search_guided_v1_pilot.py budget
    uv run python search_guided_v1_pilot.py upload
    uv run python search_guided_v1_pilot.py smoke
    uv run python search_guided_v1_pilot.py smoke-report --output search_guided_pilot_v1_smoke_report.json
    uv run python search_guided_v1_pilot.py budget
    uv run python search_guided_v1_pilot.py baseline
    uv run python search_guided_v1_pilot.py baseline-report --output search_guided_pilot_v1_baseline_report.json
    uv run python search_guided_v1_pilot.py budget
    uv run python search_guided_v1_pilot.py pilot
    uv run python search_guided_v1_pilot.py pilot-report --output search_guided_pilot_v1_training_report.json
    uv run python search_guided_v1_pilot.py checkpoint-eval --checkpoint-id cpt_...
    uv run python search_guided_v1_pilot.py checkpoint-report --checkpoint-id cpt_... --output search_guided_pilot_v1_checkpoint_report.json

`budget` cannot pass with the current failed calibration report or while its
bill is unposted. It requires the strict native calibration report and its pass gate:
120/120 ENV_DONE, at most five invalid actor forfeits, and at least eight of
15 states with both outcomes from distinct valid first actions. The launcher
also rechecks that report against the completed remote step49 run, spec, and
runtime content hash. Before training, it freshly replays all 120 native
calibration games and all 75 native baseline games.

The five-game smoke is on the **same held-out spec** as the 75-game baseline.
It must finish five native played games and post a charge before `baseline`
can submit. The baseline must finish 75 native games and post a charge before
`pilot` can submit. All cloud mutations have saved IDs and idempotency keys;
an ambiguous diagnostic is never resubmitted by the pilot.

The pilot has exactly five GSPO optimizer steps, batch size two, group size
four, maximum concurrency 12, learning rate `1e-5`, and the full-game token,
turn, and timeout limits used by calibration. It validates only 15
exploratory states at steps zero and five. The native report requires exact
step summaries `0..4`, optimizer metrics `1..5`, both complete validation
rounds, and an ENV_DONE winner grade for **every** sampled training rollout.
It regenerates every private search24 choice and guarded transition while
checking every actor prompt and unrestricted v3 action.

## Budget interpretation

The preliminary envelope allows **1,113** training rollouts although only
40 are nominal, plus 30 validation games, a five-game smoke, a 75-game
baseline, and a 75-game candidate evaluation. The gate prices remaining
games at three times the largest of: posted calibration cost per game,
posted same-spec smoke cost per game, posted baseline cost per game, and a
`$0.006` floor. It adds `$15` for optimizer work and holds a `$325` reserve
under the stated `$1,000` credit starting point. It scans visible Trajectory
specs for active organization evals and training runs, failing while they
are in flight. Posted billing may lag and diagnostic charges do not reliably
appear in the billing endpoint; the reserve covers that uncertainty.

The earlier `$17.379` bill for 200 Claude/GPT games implies a **stress unit**
of `$0.0869` per game. Applying that unit to this 1,298-game initial envelope
gives roughly `$353` including optimizer allowance; with about `$482` already
posted and the `$325` reserve, it fails the budget gate. That study used
different, more expensive model actors and is not a defensible estimate for
this Qwen-only runtime. The earlier 200-game Qwen search-teacher gate posted
`$0.4905` in managed charges and estimated `$0.7173` in deployment tokens,
or about `$0.00604` per game combined. At a `$0.006` unit, the same envelope
is roughly `$38.36` including the `$15` optimizer allowance; that older gate
used a separate deployment and is not a same-spec price guarantee. The pilot
must wait for posted calibration and smoke charges; the launcher uses those
same-protocol measurements and still fails closed if the actual unit is too
high. Five optimizer steps do not cap over-sampled rollouts or provider
spending.

## Promotion checks

After the pilot, require all native rollouts graded, at least ten used
nonflat groups, at least 20% of completed groups used, and used groups in at
least three sampling windows. A committed final step-five checkpoint may
then be evaluated on the same 75-state held-out spec as step49. Compare only
IDs 15–74: at least five percentage points higher win rate, a positive
paired 95% bootstrap lower bound, and no increase in invalid actor forfeits.
Passing this development screen does **not** promote the checkpoint; a
newly versioned fresh-rack paired full-game gate in both seats is still
required before replacing the playable model.

## Offline check

    uv run python -m unittest tests.test_search_guided_pilot tests.test_search_guided_calibration tests.test_search_guided_v1 -v

These tests check frozen source splits and hashes, full-v3 replay on train
states, remote manifest tamper rejection, cost arithmetic, exact native
training-attempt accounting, and paired independent state identity. They do
not submit cloud work or establish model improvement.
