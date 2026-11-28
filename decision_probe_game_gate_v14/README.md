# Two-probe full-game promotion gate v14

This package is **offline only at staging**. No v14 diagnostic, spec, evaluation, or deployment has been submitted. The current playable default is unchanged.

## What it measures

The candidate five-step Qwen checkpoint and the exact step-49 Qwen checkpoint are evaluated on the **same two-probe protocol at every actor turn**. Each actor receives the current league-v4 game observation, chooses two unrestricted full-control v3 probe shots, sees only each immediate cloned guarded-physics result, then chooses an unrestricted final v3 shot. The final advances the live game. The opponent seat always uses the pinned, separate, one-shot step-49 deployment (`dpy_03a842c9aa154fc48ab6e6334adb1896`, temperature 0, 4096-token turn cap). Native `Game.play` wins, fouls, 8-ball endings, groups, and ball placements determine the score. This isolates whether the candidate weights improve full games under the same inference protocol; it does not compare protocols.

The v3 action supports angle, power, side spin, top spin, elevation, cue-ball placement when allowed, and called ball/pocket. There is no shot menu or aim restriction. The match is accelerated in a cloud worker; the game does not animate during evaluation. The playable interface can later use the identical two-probe dialogue for the selected checkpoint.

## Frozen independent racks and gate

The fixture contains 35 fresh post-break racks at seeds `2700000000..2700000034` and 35 varied-break racks at `2800000000..2800000034`. They are unique and disjoint by seed, canonical ball state, and geometry from 74,930 existing ball-bearing JSONL rows, including the search-teacher fixtures. Both seats of every rack are used for both checkpoints.

The first 5 racks of each kind are the development screen: **20 games per checkpoint**. The remaining 30 of each kind are a sealed confirmation gate: **120 games per checkpoint**. The full study is 280 evaluated games plus four base-model container diagnostics. The development screen only checks that candidate score is within 0.10 of baseline and that invalid final shots increase by at most one. It does not establish improvement. The confirmation gate requires the seeded paired-rack bootstrap 95% lower bound for candidate minus baseline win/draw score to exceed zero, nonnegative post-break and varied-break deltas, nonnegative deltas in both seats of each cohort, and no increase in invalid final shots. An inconclusive or failed gate does not promote the checkpoint.

Both specs use the same staged Docker runtime and actor inference options: temperature 1, top-p 1, reasoning off, 1024 tokens per turn, 240 actor turns and 262,144 output tokens per trajectory, 10,800-second trajectory timeout, four concurrent trajectories. The large caps allow 80 attempted game shots with three actor calls each. The native reporter requires every expected task to have one `ENV_DONE` win/draw/loss reward and zero failed or cancelled attempts. It reads actor and opponent trajectory steps, checks the exact 2-probe/1-final messages for every actor turn and exact one-shot frozen messages, then replays every move through guarded `Game.play` and checks the winner, fouls, groups, action and event hashes, call counts, and score. Invalid final JSON is a scored forfeit; truncated or infrastructure-failed calls are ungraded failures.

## Cost and identity controls

The candidate must be the successful five-step checkpoint of the two-probe v2 pilot, trained from pinned step49. The launcher verifies training run, project, model, final checkpoint step, deployability, pilot group-signal audit, frozen deployment ownership, task commands, same cloud runtime content hash, and exact evaluation options. A development report is required before confirmation.

The live budget gate uses the original $1,000 credit ceiling and a $325 reserve. It requires the five-step pilot bill to be posted before any full-game spend. The development stage reserves its four diagnostics and 40 evaluation games at **3×** a per-game floor derived from the current posted 200-game historical reference, doubled for the extra probe calls. It adds the measured r8 deployment-token allowance for the frozen opponent. Before confirmation it raises the managed-cost floor to the actual posted cost per development game if higher, requires both development bills to be posted, and reserves 240 confirmation games at the same 3× margin. The gate stops if posted spend plus the current stage projection plus reserve exceeds $1,000. Posted billing can lag, so `unposted_costs_included=false` is reported explicitly. The original 200-game historical reference was $17.37907528 and is recomputed upward from those two run IDs when billing changes.

## Commands

From the workspace root, these are local-only and create no Trajectory resources:

```bash
uv run python decision_probe_game_gate_v14_run.py plan
uv run python -m unittest tests.test_decision_probe_game_gate_v14 -v
```

After the five-step pilot succeeds and its final checkpoint is known, each cloud action is explicit:

```bash
uv run python decision_probe_game_gate_v14_run.py budget
uv run python decision_probe_game_gate_v14_run.py diagnose --training-id trn_... --checkpoint-id cpt_...
uv run python decision_probe_game_gate_v14_run.py upload --training-id trn_... --checkpoint-id cpt_...
uv run python decision_probe_game_gate_v14_run.py submit-dev --training-id trn_... --checkpoint-id cpt_...
uv run python decision_probe_game_gate_v14_run.py report-dev
uv run python decision_probe_game_gate_v14_run.py budget
uv run python decision_probe_game_gate_v14_run.py submit-confirm
uv run python decision_probe_game_gate_v14_run.py report-confirm
```

`diagnose` starts four base-Qwen container/format checks; the diagnostic API cannot select the trained checkpoint. Each diagnostic must contain at least one guarded physical shot as well as a native grade. The two development evaluations test the exact step-49 and candidate checkpoints. `status` reads saved local IDs without submitting work. A failed, incomplete, or over-budget gate halts before the next paid stage. The v13 one-shot full-game gates are separate and are not used for this two-probe comparison.
