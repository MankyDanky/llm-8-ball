# Independent full-game gate for the v4 continuation

This gate is prepared offline for the 20-step continuation run
`trn_9ed4c854167c4ebfa5bcb15b7c52bcfd`. It has **not** been uploaded or
submitted. It does not change the playable step-49 bot. Its match uses the
same `prompt_v14` observation and system prompt for both policies, all v3
shot controls, the guarded playable `Game.play` physics, and native game
win/draw/loss as reward. The frozen opponent is step49 checkpoint
`cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0` on deployment
`dpy_03a842c9aa154fc48ab6e6334adb1896`.

The candidate is selected **before** seeing any of these games. Once the
continuation succeeds with 20 optimizer updates and complete held-out rounds
at steps 0, 10, and 20, select the deployable step-10 or step-20 checkpoint
with the higher reward on the same eight held-out tasks. A tie selects step10.
The selected checkpoint is pinned in the launcher state. The development
games check wiring and price; their win rate cannot select a checkpoint or
authorize promotion.

| Stage | Post-break racks | Varied-break racks | Both seats | Purpose |
| --- | ---: | ---: | ---: | --- |
| Development | 4 | 4 | 16 games | Native replay and price screen |
| Confirmation | 50 | 50 | 200 games | Independent promotion test |

The fixture SHA256 values are
`05cd13428e86586e99b8ed7ee0b423ecb568d1297b5a68970b680ad79906045e`
for development and
`dc8de00069acb21694d9b43e8b3b7d5541fdfadd6c503848191304f24838093c`
for confirmation. The staged runtimes have distinct SHA256 values
`4ea64d2a8c99bcbe2e9125d29f7f1b32dea67fd5355464ce94be503877a61c83`
and
`9bcdbc885eb43d5271f361714114cf0f020edac7606f28b1b107d701354cb63e`.
The development runtime excludes confirmation openings. The fixtures do not
overlap the 76,268 prior JSONL pool states audited locally.

The [native report](report.py) verifies the complete cloud run, exact model
and options, runtime hash, one trajectory per game, native reward component,
and every candidate and frozen-player turn by guarded physical replay. The
predeclared 200-game promotion rule requires candidate score at least 55%,
paired-rack bootstrap 95% lower bound above 50%, at least 50% in both seats
and both opening cohorts, no more invalid actions or fouls than step49, and
at most four shot-limit draws. Development results can never pass.

## Budget and staged submission

The budget protects 66 credits for this gate (diagnostics 2, development
upload 2, development games 5, confirmation upload 2, confirmation games 55),
31 for GPT/Claude, 66 for a separate comparison using the exact live step-49
prompt and output limit, two credits each for the earlier v5 screen and seeded
mini-screen, and the original 150-credit margin. The old 70-credit v4 pilot
training allowance remains held until its completed run and posted bill are
reconciled with the first game's gate bills. The v16 planning floor is
**577.3128 credits before reconciliation** and **508.3128 credits afterward**,
retaining
one-credit tails for the pilot and first gate. These are planning holds, not
charges. Both screen holds remain until separately reconciled. Before *any*
paid step, the launcher requires:

1. The first gate's complete 200-game native report and completed cloud run.
2. The terminal pilot training bill and first-gate development and confirmation
   bills observed unchanged at least 30 minutes apart. Each has a separate
   one-credit allowance for delayed charges.
3. A provider wallet quote checked within 15 minutes that meets the 508.3128
   reconciled floor. It must reflect the pilot and first-gate posted bills:
   absent documented new credits, it cannot exceed the old 542.04 pre-run
   quote minus those bills (with 0.01 rounding tolerance). The old quote is
   never a current balance.
4. An explicit `--paid` flag on the paid command.

For example, pilot and first-gate bills of 0.66 and 17.38 credits would reduce
the old 542.04 quote to 524.00 if no other wallet changes occurred. That
fresh balance clears the 508.3128 floor by 15.6872 credits. The posted bills
are recorded in the reconciliation receipt and are **not subtracted again**.
If other charges reduce the fresh wallet below the floor, paid stages block.

These are local planning controls. Trajectory does not enforce a dollar stop
for an evaluation. A bill change restarts the 30-minute reconciliation window.
No cloud resources are created by `plan`, `status`, `select`, or
`reconcile-pilot`.

```sh
uv run python hybrid_continuation_gate_v16_run.py plan
uv run python hybrid_continuation_gate_v16_run.py select --checkpoint-id cpt_...
# After the first 200-game gate has a complete native report and posted bill:
uv run python hybrid_continuation_gate_v16_run.py reconcile-pilot
# Repeat reconcile-pilot at least 30 minutes later; paid steps follow only
# when the current wallet has been checked and the shared hold fits.
uv run python hybrid_continuation_gate_v16_run.py diagnose --case post-0 --wallet-balance ... --wallet-checked-at ... --paid
uv run python hybrid_continuation_gate_v16_run.py audit-diagnostics
uv run python hybrid_continuation_gate_v16_run.py upload-dev --wallet-balance ... --wallet-checked-at ... --paid
uv run python hybrid_continuation_gate_v16_run.py submit-dev --wallet-balance ... --wallet-checked-at ... --paid
uv run python hybrid_continuation_gate_v16_run.py report-dev
uv run python hybrid_continuation_gate_v16_run.py upload-confirm --wallet-balance ... --wallet-checked-at ... --paid
uv run python hybrid_continuation_gate_v16_run.py submit-confirm --wallet-balance ... --wallet-checked-at ... --paid
uv run python hybrid_continuation_gate_v16_run.py report-confirm
```

Run diagnostics for `post-0`, `post-1`, `break-0`, and `break-1`. The
development report and its posted bill are required before submitting
confirmation. The confirmation report is the source for any model promotion
or GPT/Claude comparison. It is never an automatic playable-model switch.

Offline verification:

```sh
uv run python -m hybrid_continuation_gate_v16.openings verify
uv run python -m unittest tests.test_hybrid_continuation_gate_v16 tests.test_hybrid_continuation_gate_v16_run -v
```
