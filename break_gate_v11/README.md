# Evaluation-only varied-break full-game gate

This supplemental gate starts **at the break**, then plays the unchanged
league-v4 full-game loop to the 8-ball ending or 80-shot cap. It contains 100
frozen, legal racks at seeds 1,300,000,000 through 1,300,000,099, each with
the learner in both seats, for 200 games against the fixed step-49 deployment.
There is no training split. Do not use these openings for training, validation,
checkpoint selection, or repeated candidate tuning. The candidate must first
be frozen by the separate v10 final holdout.

The playable game and this benchmark call the same
play.rack.make_varied_break(seed) function. It keeps the 8 in the center,
places one solid and one stripe in the two rear corners, and varies physical
rack angle, apex position, row spacing, and small settling offsets. The cue is
behind the head line and the model chooses its full angle, power, two-axis
spin, elevation, and cue placement. The frozen JSONL hash is
33b590d7b38b9d34d529c5bb18c7bd01b49068d9fded38a0444bf6e515e1ea8f.
Every rack is replayed from its seed and checked for full ball inventory,
nonoverlap, exact IDs, unique geometry, and overlap with prior datasets.

The old rack builder changed ball numbers while retaining one physical
triangle geometry across seeds. A fixed 90°/0.90-power shot on these v11 racks
produced **100 distinct final physical geometries**, **47 different
first-contact/pocket/foul outcome patterns**, pocket counts of 0–3, and a
0.92082 m spread in cue final x. The same audit passed in the staged guarded
runtime. This is a reference-action diversity check, not model performance.

packaging.stage_runtime starts with the pinned v8 guarded Pooltool runtime,
pins the v3 prompt/parser/planner and v4 game loop, then stages the shared rack
generator and v11 opening/entrypoint. The v11 entrypoint changes only the
episode seed and initial break state in the v4 loop; its observation, rules,
full-control parser, frozen opponent, 92% outcome/8% shot-quality reward, and
physics transitions remain the same as the playable game. Native reward
explanations record the rack hashes and simulated first-break event.

Offline checks:

~~~sh
uv run python -m break_gate_v11.openings verify
uv run python -m break_gate_v11.openings probe
uv run python -m unittest tests.test_break_gate_v11 tests.test_break_gate_v11_run -v
uv run python -m break_gate_v11.run plan
~~~

No cloud resources have been created for v11 by these checks. After one
candidate is selected in the sealed v10 final gate, the idempotent launcher
can upload, run one managed diagnostic per seat, and compare the exact
step-49 source and selected candidate:

~~~sh
uv run python -m break_gate_v11.run upload
uv run python -m break_gate_v11.run diagnose --seat 0
uv run python -m break_gate_v11.run diagnose --seat 1
uv run python -m break_gate_v11.run baseline --candidate-training-id trn_SELECTED --candidate-checkpoint-id cpt_SELECTED
uv run python -m break_gate_v11.run candidate
uv run python -m break_gate_v11.report evr_BASELINE evr_CANDIDATE --candidate-training-id trn_SELECTED --candidate-checkpoint-id cpt_SELECTED
~~~

The reporter requires 200 distinct, native ENV_DONE games per run, zero
failed/cancelled rollouts, all rack/seat identities, exact frozen rack hashes,
an actual first shot from break phase whenever a shot was played, native
outcome and reward components, source checkpoint ownership, identical
spec/runtime/opponent/options, and a 100-rack paired bootstrap comparison.
It separately reports break fouls and eight-on-break results, because a
repeatable one-shot break win previously distorted full-game comparisons.
