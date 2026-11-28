# Secondary varied-break full-game gate

This is a separate, evaluation-only check of the **one checkpoint already
selected by the primary decision-game-v13 gate**. It has no candidate-selection
command. The launcher reads the primary gate's immutable local selection and
binds the selected pilot checkpoint to this runtime before upload. If that
selection changes, subsequent commands and the reporter reject the comparison.

The 100 frozen playable break racks use fresh seeds `2,200,000,000` through
`2,200,000,099`, each evaluated in both actor seats: 200 complete games per
checkpoint. The JSONL SHA-256 is
`f1e7e32f508b0d37e72648831ee98d37b203ec6479d552f4e90888d36dec8f6a`.
Every rack is regenerated and checked for full legal inventory, nonoverlap,
distinct physical geometry, and disjointness from prior task/opening files.
The 8 stays centered and the rear corners contain opposite groups. The player
can choose the full v3 shot: aim angle, power, two-axis spin, elevation, cue
placement, called ball/pocket, and safety. The normal v4 observation, guarded
Pooltool transition, game rules, fixed step-49 opponent, 80-shot cap, and
92% match outcome/8% shot-quality reward remain in force. The report audits
the actual opening break event, including eight-on-break outcomes.

The predeclared **secondary** check passes when the 95% paired-rack bootstrap
lower bound for candidate minus step-49 win rate is **greater than −0.05**.
It checks for a material regression on breaks; it does not replace the
primary 400-rack post-break improvement gate. The reporter requires 200/200
native `ENV_DONE` games per run, zero failed or cancelled rollouts, exact
opening/seat identities and hashes, native reward components and formula,
source checkpoint ownership, and identical spec/runtime/options/opponent.

Local checks (no cloud submissions):

```sh
uv run python -m decision_game_break_gate_v13.openings verify
uv run python -m decision_game_break_gate_v13.openings probe
uv run python -m unittest decision_game_break_gate_v13.test_gate -v
uv run python decision_game_break_gate_v13_run.py plan
```

After the primary gate has frozen its candidate, the idempotent launcher can
submit the secondary spec, diagnostics, and two evaluations:

```sh
uv run python decision_game_break_gate_v13_run.py upload
uv run python decision_game_break_gate_v13_run.py diagnose --seat 0
uv run python decision_game_break_gate_v13_run.py diagnose --seat 1
uv run python decision_game_break_gate_v13_run.py baseline
uv run python decision_game_break_gate_v13_run.py candidate --detached
uv run python decision_game_break_gate_v13_run.py status
uv run python -m decision_game_break_gate_v13.report evr_BASELINE evr_CANDIDATE
```

The staged runtime was smoke-tested locally: 100 pinned racks load into a
`break`/`behind_line` game and `physics_v2.engine.simulate` resolves through
`physics_v8.guard`. A fixed reference break on the staged runtime yielded 100
distinct final physical geometries and 39 outcome patterns. No Trajectory
resource was submitted by these offline checks.
