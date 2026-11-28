# Same-checkpoint open-table prompt gate

This offline-first package tests whether giving the player model one geometry
hint per legal open-table ball improves **complete pool games**. It compares the
unchanged league-v4 observation against the opt-in `prompt_v12` coverage
variant. Both arms use the same committed Qwen step-49 checkpoint, strict v3
shot JSON, guarded playable physics, frozen step-49 opponent, and rules. Only
the actor's regular, open-table hint rows differ. The playable prompt stays
unchanged unless the final report passes the predeclared switch gate.

The benchmark has 50 fresh deterministic racks: 25 post-break and 25 varied
physical break starts. Each rack is played with both actor seats and both
prompt variants (200 test games). The opening file has SHA256
`3eb2842ec9e61bf72baf7ec3519e852df139498bb1d0b2e546a55038edc0d32e`.
The local opening verifier compares 76,050 physical state rows from prior
train/test cohorts and rejects overlapping state or ball geometry hashes.
No train tasks exist in this benchmark.

## Local preflight

```sh
uv run python prompt_gate_v12_run.py plan
uv run python -m unittest tests.test_prompt_gate_v12 tests.test_prompt_v12_coverage -q
```

`plan` is offline. The staged runtime digest pinned by the launcher is
`e1ca96e1c8d2be19e7b378adaf5874d6aa5eab6640e1fe40a17f2d4c461966c0`.
The local tests verify actor prompt isolation, byte-identical break prompts,
guarded staging, native error cleanup, complete pairing, and report behavior.

## Cloud sequence, only after budget approval

`budget` is a read-only check. It sums posted Trajectory charges, blocks while
another visible run is active, and requires a $60 allowance for this entire
experiment plus a $325 reserve under the user's reported $1,000 starting
credit. This is a planning gate: the API does not expose a verified wallet
balance or dollar-denominated provider auto-stop, and recent costs may be
unposted. The $60 bound is deliberately above the previously posted $17.38
for a 200-game evaluation; frozen deployment inference may be billed
separately. Run a diagnostic and observe actual duration and itemized cost
before assigning a wall-clock estimate to the full job.

```sh
uv run python prompt_gate_v12_run.py budget
uv run python prompt_gate_v12_run.py diagnose --diag-index 0
# Once diagnostic 0 completes and replays exactly, submit 1 through 7.
uv run python prompt_gate_v12_run.py diagnose-batch
uv run python prompt_gate_v12_run.py status
# Repeat diagnose-batch later to audit cases that were still pending.
uv run python prompt_gate_v12_run.py upload
uv run python prompt_gate_v12_run.py submit
uv run python prompt_gate_v12_run.py status
uv run python prompt_gate_v12_run.py report
```

Eight managed diagnostics cover one post-break and one varied-break rack in
both seats and both prompt arms. `diagnose-batch` requires a clean native audit
of diagnostic 0, checks the live budget and source once, and starts the other
seven cases sequentially. It reports pending cases and audits completed cases;
rerunning it reuses saved receipts and audits newly completed cases. All eight
must finish with native `ENV_DONE`, one physical shot, and an exact guarded
transcript replay before the spec is uploaded. `upload` repeats that full
audit. If Trajectory definitively rejects another start because the diagnostic
concurrency limit is full, the batch stops and can be rerun after a slot opens.
The launcher persists no-retry receipts in
`.trajectory-prompt-gate-v12-state.json` and refuses a changed source digest.
The 200-game eval uses eight concurrent trajectories, 100 model turns and
7,200 seconds per trajectory as generous ceilings; these are ceilings rather
than estimates.

The report audits native task selection, model checkpoint, inference options,
run completion, rewards, actor and fixed-opponent prompts, and an exact guarded
replay of all 200 games. It pairs both seats within each rack and bootstraps
50 rack-level deltas. The switch gate requires the 95% lower confidence bound
for `v12 - v4` win rate to exceed zero, with no increase in invalid actor
shots or actor fouls. A failed audit or non-positive result means retain v4.

The [offline source audit](../prompt_v12/README.md) explains why this specific
coverage change merits evaluation. Historical prompt A/Bs in `RUNS.md` show
that broader prompt rewrites hurt the same checkpoint, so this variant does
not alter the physics, action schema, or ball-in-hand hint semantics.
