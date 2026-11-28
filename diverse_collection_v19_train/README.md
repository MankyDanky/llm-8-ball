# V19 dual-continuation pilot candidate

This is a new, post-screen training proposal. The v18 full native screen
completed 1,608/1,608 exact-prompt shots with valid physical first-event and
reward audits, but its original three-repeat weighted signal gate **failed**:
0.215328 against the required 0.30. Its independent reward alignment also
**failed**: 13 reversals among 54 decisive pairs (24.1%) against a 10% limit.
Neither failed report is changed or relabeled as passing.

V19 keeps the same 474 distinct train tables, 72 rack-disjoint development
tables, unrestricted v3 shot JSON, playable `Game.play` physics, and selected
exact live prompt. It changes the training reward for a clean continuing shot
to 0.45 guarded search24 win + 0.45 separately implemented physics search8 win
+ 0.10 original physical tactical quality. Invalid actions and first-shot fouls
remain zero; an immediate legal win remains one. The v18 native model actions
were regraded offline under both deterministic continuations before selecting
six repeats for qualifying hard/rare states. This yields 40 qualifying hard or
rare states and 9 anchors, or 249/674 = 36.94% signal-bearing train tasks.
There are 49/129 eligible unique training groups and 29/72 development groups.

The disjoint third-policy holdout **failed**: three reversals in 12 decisive
tables (25%) against its 20% ceiling. The strict runner is blocked by that
result. A separate `diverse_collection_v19_exploratory_run.py` path permits an
explicitly experimental 20-step training pilot with the failed audit pinned in
its spec and receipt. It cannot establish stronger full-game play or promote
the checkpoint without an independent full-game evaluation.

`uv run python diverse_collection_v19_train_run.py plan` and
`uv run python diverse_collection_v19_exploratory_run.py plan` are read-only.
The exploratory path freezes all evidence, then requires guarded wallet
preflight, six native image diagnostics, upload, and finite 20-step GSPO
submission before training.
Trajectory has no provider-side dollar or total-rollout auto-stop.
