# V5 native screen and next exploration check

The frozen 108-table, four-response screen is recorded in
`diverse_v5_native_sample_report.json` (SHA-256
`12e0bd5b0d36f123b4d9abe3ba5faf2e90dc3635c6608129edf50c2d37c32f42`).
All 432 trajectories ended `ENV_DONE` and their prompts, responses, reward
components, and winners passed exact local regrading; schema-valid shots were
physically replayed through `Game.play`. The report's eight
predeclared gates passed 6/8. The failed gates were 11 train states with joint
clean reward-and-winner variation versus the required 12, and variation in four
v6 train strata versus the required five. The held-out test passed its two
corresponding signal gates (six joint-signal states across three v6 strata).
There is no basis for launching the v5 long training run under this gate.

The main problem is repeated actions on broad states: 23/30 v6 train states
and 23/30 v6 test states yielded the same parsed valid shot in all four
responses. In each split, 82/120 valid v6 responses duplicate another response
on the same state. This is action collapse, not just close rewards from the
0.10 tactical term. The v1 safety/position cases were more varied. The base
model still produced 430/432 schema-valid replies, 27/4 physically checked
defensive leaves on train/test safety tables, and 10/6 useful side-spin
position shots. No clean safety-scenario response declared `intent=safety`;
the defensive-leave metric is based on the actual simulated table, not
declared intent.

## Offline proposal: seeded v5 presentation mini-screen

Keep the exact v3 shot JSON, legal range, physical `Game.play`, and v14 public
table facts. Give every response a logged `presentation_seed`, derived solely
from a fixed domain tag, the public state SHA, and its repeat index. Use that
seed to vary the order of *the same* physically checked advisory examples and
one short optional exploration cue. The cue rotates among direct pot, position,
defense, and alternate legal break or shot geometry. It must explicitly allow
the model to choose any angle, power, side/top spin, elevation, legal cue-ball
placement, call, and safety intent. A cue is never a hidden target or a forced
action. At inference, send the same seeded observation format; a caller can
sample multiple seeds and physically score candidate shots before playing one.

This is a hypothesis about eliciting distinct valid shots, not an assertion
that prompt variation makes the model better. The format must not expose reward
witnesses, continuation outcomes, private source metadata, or future states.
Fix the seed derivation and message rendering before any paid evaluation.

### Predeclared 32-shot mini-screen

Use the same step-49 checkpoint, model, temperature 1, top-p 1, reasoning off,
and four responses per table. These eight v6 tables are pinned by original
split and source task ID; each had one identical parsed valid action across
all four v5 screen responses:

| Split | Scenario | Source task ID | V5 first-shot fouls |
| --- | --- | ---: | ---: |
| train | broad_open | 5205 | 0 |
| train | bih_solids | 8350 | 0 |
| train | hard_no_clear | 852 | 4 |
| train | break | 2399 | 0 |
| test | broad_stripes | 2 | 0 |
| test | bih_stripes | 11 | 0 |
| test | last1_stripes | 21 | 0 |
| test | break | 14 | 0 |

Pass only if all conditions hold, without editing thresholds after submission:

1. All 32 managed trajectories end native `ENV_DONE` and independently replay
   the exact seeded prompt and reward component; every schema-valid shot has a
   full v3 parsed action and matching `Game.play` result and final winner.
2. At least 31/32 replies are schema-valid; all eight tables have four unique
   trajectory IDs and the expected seed for each repeat.
3. At least four of eight tables have at least two **distinct parsed valid
   actions**, counting full shot payloads rather than textual JSON variants.
4. At least two of eight tables have clean-shot hybrid reward spread >= 0.02,
   with at least one of those showing both terminal winners among clean shots.
5. Total first-shot fouls are at most six (v5 baseline four plus two), and the
   `hard_no_clear` table has at least one clean response.

Passing this small screen would authorize designing a separately frozen full
follow-up signal screen, not a long training run. That full screen should use the
same eight v5 physical signal gates plus a predeclared broad-v6 action-diversity
gate, on leak-free train/test tables. The v5 failed gates remain failed and
must never be retroactively changed.

### Required local tests before upload

- For fixed public state and seed, the observation bytes are deterministic;
  different seeds alter only advisory order/cue, never the base v4 state facts
  or physically checked candidate data.
- Every seed is derivable from public state identity and repeat index, stable
  across local/cloud packaging, and independent of split labels, rewards,
  winning shots, or future continuation.
- The parser accepts the unchanged complete v3 control surface, including
  nonzero side/top spin, elevation, legal ball in hand, calls, and safety intent.
- The seeded native harness physically grades an action identically to the v5
  grader, and reports `ENV_DONE` only after a complete reward component.
- Train/test geometry and rack exclusions from the v5 source selection remain
  intact; test seeds and state identities cannot appear in training tasks.

The offline spec, runtime, launcher, and tests now live in
`diverse_collection_v5_seeded/` and `diverse_collection_v5_seeded_screen.py`.
`plan` passed locally. No paid diagnostic, spec upload, evaluation, or training
run has been submitted for this remedy.
