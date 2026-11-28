# Decision-v11 full-game promotion gate

This evaluation compares one checkpoint from the decision-v11 pilot with the
current playable step-49 checkpoint. The candidate is selected from the pilot's
validation results **before either gate evaluation starts**. The selected ID and
staged runtime digest are saved once and cannot be changed by the launcher.
There is no training or automatic deployment in this gate.

## Frozen primary protocol

- Incumbent: `cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0` from
  `trn_6ccf4637e4cf4695a86fa98d10de3278`.
- Candidate: one deployable checkpoint with at least one optimizer step from
  decision-v11 pilot `trn_fbef1751165a44ce9f1b6a61fcdc2031`.
- Opponent in both evaluations: exact deployed step 49,
  `dpy_03a842c9aa154fc48ab6e6334adb1896`.
- Exactly 400 new legal post-break openings, seeds `2,100,000,000` through
  `2,100,000,399`, with each checkpoint playing both actor seats on each
  opening. There are 800 full games per checkpoint. The opening file SHA-256 is
  `82e792bd356a6e02148c261cafedb45c867741aa72b58c67144cf408cf292fdf`.
  The audit rejects a repeated seed, state, or ball geometry against committed
  pool train and test datasets. These seeds are separate from decision-v11
  train/development rack seeds and all earlier full-game gates.
- The staged runtime pins the v4 game loop and observation, the full v3 shot
  parser and prompt, and guarded Pooltool physics with postshot state checks.
  Shot angle, power, spin, elevation, legal cue placement, called ball and
  pocket, and safety remain available. Both runs use the same uploaded spec,
  frozen opponent, Qwen model, temperature-zero options, and runtime hash.

**Sole primary statistical criterion:** on these 400 paired racks, compute the
candidate-minus-incumbent win-rate difference by averaging the two seat
differences within each rack. Bootstrap the 400 rack differences 10,000 times
with the reporter's fixed seed. The gate passes only when the percentile 95%
interval has a lower bound **strictly greater than zero** and all 1,600 games
pass the exact native `ENV_DONE` audit. A failed, incomplete, or unauditable
gate does not justify promotion. Fouls, seat splits, match reward, and a
second calculation excluding all racks with an invalid-shot forfeit in either
run are diagnostics; they cannot override the primary result. The gate may be
run once for the selected checkpoint and must not be reused to select a later
checkpoint.

This primary cohort starts after a neutral legal break. The separate
`decision_game_break_gate_v13` package checks 100 fresh varied-break racks,
including the opening shot shown by the browser game. Its predeclared
secondary criterion is a paired-rack 95% interval lower bound above −5
percentage points. Neither check proves exact GamePigeon physics parity.

## Offline checks and cloud sequence

```sh
uv run python -m decision_game_gate_v13.openings verify
uv run python decision_game_gate_v13_run.py plan
uv run python -m unittest decision_game_gate_v13.test_gate -v
```

After reviewing the pilot's validation and choosing its one candidate:

```sh
uv run python decision_game_gate_v13_run.py select --checkpoint-id cpt_...
uv run python decision_game_gate_v13_run.py upload
uv run python decision_game_gate_v13_run.py diagnose --seat 0
uv run python decision_game_gate_v13_run.py diagnose --seat 1
uv run python decision_game_gate_v13_run.py baseline
uv run python decision_game_gate_v13_run.py candidate --detached
uv run python -m decision_game_gate_v13.report evr_BASELINE evr_CANDIDATE
```

The two evaluations run on Trajectory after submission, even if the laptop
closes. The final reporter independently audits every game, one native reward
component, its winner and outcome, seat and opening identity, the 92/8 reward
formula, the source checkpoint owner, and identical runtime and inference
settings. The launcher uses saved idempotency keys so retrying a command does
not intentionally create another run.

The earlier v12 800-game managed evaluation posted roughly $2.34 per run.
Plan for the additional frozen-opponent inference and delayed charges before
submitting both 800-game runs; the SDK does not enforce a dollar stop.
