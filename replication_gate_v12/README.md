# Independent step-75 replication

This evaluation asks one question: does the **already selected** step-75
checkpoint beat the playable step-49 checkpoint on fresh post-break games?
The previous sealed v10 result was 111/200 versus 100/200, a +5.5 percentage
point difference whose paired 95% interval included zero. This v12 cohort is
independent confirmation, not another checkpoint selection set.

## Frozen protocol

- Candidate: training run `trn_8926f7ec50144e02932b402d21edb59b`, committed
  step-75 checkpoint `cpt_da082c1f-1f08-4f9b-9790-4f4a1e67a009`.
- Incumbent: training run `trn_6ccf4637e4cf4695a86fa98d10de3278`, playable
  step-49 checkpoint `cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0`.
- Opponent for both actors: frozen step-49 deployment
  `dpy_03a842c9aa154fc48ab6e6334adb1896`.
- Exactly 400 new legal post-break openings, seeds `1,600,000,000` through
  `1,600,000,399`, each played in both actor seats: 800 games per checkpoint.
  The frozen opening JSONL SHA-256 is
  `40db8afbd664e5d853af92c347d4a7bf7a2ee0e526e0015bb4f4e74a87d7c438`.
  Generation uses the same `match_cloud_v4.snapshots.generate_snapshot`
  routine as v10. The local audit rejects any repeated seed, state, or physical
  geometry against existing committed train and test JSONL datasets.
- The staged runtime pins the v8 guarded Pooltool engine, v4 game loop and
  observation, v3 full-control shot parser and prompt, and frozen opponent.
  Angle, power, side spin, top spin, elevation, ball-in-hand cue coordinates,
  called ball/pocket, and uncalled safety remain available. Both evaluations
  use the same immutable spec/runtime, temperature 0, thinking off, and v8
  inference limits. There is no train split or model update.

**Sole primary statistical gate:** on these 400 paired racks, compute the
candidate-minus-incumbent win-rate difference by averaging the two seat
differences within each rack. Bootstrap those 400 rack-level differences
10,000 times with the fixed reporter seed and take the percentile 95%
interval. The gate passes **only if its lower bound is strictly greater than
zero**, after all 1,600 trajectories pass the exact native `ENV_DONE` audit.
No promotion follows a failed, incomplete, or unauditable gate. Fouls,
called pots, invalid shots, seat splits, match score, and the older v10 result
are reported as diagnostics; none can substitute for this sole gate. The
checkpoint pair and gate will not be changed after seeing v12 results, and
these openings will not be used to tune or choose another checkpoint.

The v11 varied-break gate is a separate distribution check if the replication
passes; it starts at the opening break and preserves all player controls.
Passing v12 alone does not establish improvement at the break or GamePigeon
physics parity.

## Local checks and cloud sequence

These commands perform no cloud submissions:

```sh
uv run python -m replication_gate_v12.openings verify
uv run python -m unittest tests.test_replication_gate_v12 tests.test_replication_gate_v12_run -v
uv run python replication_gate_v12_run.py plan
```

The launcher has unique idempotency keys, checks the frozen v10 selection,
and requires both clean seat diagnostics. By default, `candidate` audits all
800 incumbent games before submission. `candidate --detached` checks that the
exact 800-task incumbent evaluation was successfully created with the frozen
spec, checkpoint, model, and inference options, then submits the candidate
while the incumbent still runs. Both evaluations continue on Trajectory if
the local laptop closes. The final reporter still requires complete native
`ENV_DONE` audits for both runs before applying the predeclared gate.
These commands submit cloud resources:

```sh
uv run python replication_gate_v12_run.py upload
uv run python replication_gate_v12_run.py diagnose --seat 0
uv run python replication_gate_v12_run.py diagnose --seat 1
uv run python replication_gate_v12_run.py baseline
uv run python replication_gate_v12_run.py candidate --detached
uv run python -m replication_gate_v12.report evr_BASELINE evr_CANDIDATE
```

At the last posted billing snapshot, the v10 incumbent 200-game evaluation
cost $0.586; its candidate evaluation had not posted. Linear scaling gives
about $2.34 per 800-game run, or $4.69 for the pair, **before** delayed
deployment/runtime charges. Use $25 as a 5× planning estimate and check
posted plus pending charges before submission. Trajectory has no verified
wallet balance or automatic dollar stop exposed by the SDK.
