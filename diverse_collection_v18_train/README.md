# V18 finite GSPO pilot

`uv run python diverse_collection_v18_train_run.py plan` is local and creates no
Trajectory resource. It previews 474 unique training positions across all 15
reachable v6 strata plus 24 rare safety/position states, and 72 development
positions on disjoint racks. Every action remains the full v3 JSON shot: angle,
power, both spin axes, elevation, and conditional cue placement/call. The
guarded playable `Game.play` physics and the frozen search24 terminal/tactical
reward are used without an action menu.

The runner cannot freeze a curriculum until the exact live v17 200-game
confirmation, 201-prompt × 8-response v18 native signal screen, and independent
reward-order audit pass. The screen qualifies hard/rare positions for the
predeclared threefold sampling rule; all other positions remain in the spec.
The resulting 20-step GSPO run uses batch 8, group 8, the exact selected live
prompt, a 4,096-token shot cap, and validation on all 72 development states
every five optimizer updates. It starts from the v17-selected checkpoint with
fresh optimizer state. Its task and runtime hashes are pinned before upload.
The 200-game v17 confirmation may select the pilot as a **training-only
experimental parent** when its paired score is at least 70%, the lower 95%
bound beats parity, both seats and opening cohorts reach parity, invalid shots
do not regress, and at most four games draw. This separate rule never changes
the predeclared browser promotion gate. The actual v17 result was 149–51, but
pilot fouls were 12.3332% versus 10.1152% for step 49; the playable bot stays
on step 49 while v18 tries to fix that regression.
Six native training-image diagnostics cover break, open, assigned stripes,
solids with ball in hand, eight-ball finish, and safety. The full signal screen
also checks spin and the remaining phases.

After those native gates have passed, the CLI sequence is:

```text
uv run python diverse_collection_v18_train_run.py freeze
uv run python diverse_collection_v18_train_run.py preflight --wallet-balance BALANCE --wallet-checked-at ACTUAL_UTC
uv run python diverse_collection_v18_train_run.py diagnose --paid --wallet-balance BALANCE --wallet-checked-at ACTUAL_UTC
uv run python diverse_collection_v18_train_run.py audit-diagnostic
uv run python diverse_collection_v18_train_run.py upload --paid --wallet-balance BALANCE --wallet-checked-at ACTUAL_UTC
uv run python diverse_collection_v18_train_run.py submit --paid --wallet-balance BALANCE --wallet-checked-at ACTUAL_UTC
uv run python diverse_collection_v18_train_run.py status
```

The preflight accepts a current wallet quote or the pinned 03:25 UTC quote
only while its two-hour, 15-credit drift guard remains valid. It reserves a
conservative allowance for 12,800 training attempts,
720 validation attempts, six diagnostics, and optimizer charges under a 50-credit pilot stage
cap inside the existing 100-credit training envelope. Trajectory limits
optimizer steps but provides no provider-enforced credit or total-attempt stop;
the run continues in the cloud when the laptop is closed. A new paid stage
requires the prior stage's posted bill and independent held-out game evidence.

The existing v5 test source has only 141 distinct rack seeds, so it cannot
provide 72 development plus 300 sealed shot states with disjoint racks. The
sealed 300-state skill set needs fresh reachable test racks before any final
promotion claim. No test outcome or private witness action enters curriculum
selection.
