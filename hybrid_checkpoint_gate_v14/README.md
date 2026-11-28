# Same-prompt full-game checkpoint gate for v14

This is a **local-only staged evaluation** for a possible checkpoint trained
with the `diverse_collection_v4` post-break spec. It has not been uploaded or
run on Trajectory, and it does not change the playable bot. The frozen
opponent is the exact playable Qwen step-49 checkpoint
`cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0` on deployment
`dpy_03a842c9aa154fc48ab6e6334adb1896`.

Each game puts the candidate in one seat and step49 in the other. Both receive
the same `physics_v3.prompt.SYSTEM_PROMPT` and
`prompt_v14.observation(game, shot_number)` on every turn. Both use the full
v3 shot JSON parser and guarded playable `Game.play` physics. The staged
`Game.play` function is AST-identical to the current browser game's method.
Model calls use temperature 0, top-p 1, thinking off, and 1,024 output
tokens. Native reward is the game win/draw/loss. The v4 shot-level hybrid
reward remains the training signal; it is not substituted for game outcome
in this gate.

The gate reuses the **unrun** v13 gate's precommitted opening fixtures so
that the physical tables stay pinned. The development and confirmation files
are hash-disjoint from each other and prior source data. Confirmation bytes
are excluded from development runtime packages.

| Stage | Post-break racks | Varied-break racks | Both seats | Use |
| --- | ---: | ---: | ---: | --- |
| Development | 4 | 4 | 16 games | Check wiring and measure cost |
| Confirmation | 50 | 50 | 200 games | Independent promotion decision |

Development JSONL SHA256:
`0f535a2a9b8f8b1299a5a23fa0a861b440c9281ac88cbfa18a595da7d9523d39`.
Confirmation JSONL SHA256:
`a4092efa8e23bd5cf7871af0c3da307bfe248aa88d6d2d20d8a13ebbbb5c7675`.

The [report](report.py) fails closed unless every native game completes with
`ENV_DONE`, has one unique task and outcome, matches the pinned checkpoint,
options, and cloud runtime hash, and replays both model transcripts turn by
turn through the guarded game. It checks the native reward component and
aggregate mean against the physical replay. It then pairs both seats by rack
and bootstraps the 100 confirmation rack scores.

The predeclared promotion rule requires **all** of:

1. Confirmation candidate score at least 55%, with the paired-rack 95%
   bootstrap lower bound above 50%.
2. At least 50% score in each seat and each opening cohort.
3. No more invalid candidate actions than frozen actions.
4. Candidate foul rate no higher than the frozen opponent's foul rate, using
   each policy's actual physical shot count.
5. At most four 80-shot draws.

Development results can never pass this rule. Passing is evidence for a
playable-model switch and does not itself switch the browser server. A
checkpoint must be selected and its source training run, optimizer step,
deployment compatibility, and cost checked separately before any cloud
submission. The staged [launcher](../hybrid_checkpoint_gate_v14_run.py)
enforces those checks; it has submitted no cloud resource yet.

The launcher is pinned to v4 pilot
`trn_b07b1d247325418f84588877df4d80e2`. It requires a committed
checkpoint with at least one completed optimizer update. Development is a
16-game wiring, native replay, and cost diagnostic; its win rate is descriptive.
Confirmation requires that complete development audit and a posted bill, then
applies the strict 200-game promotion rule above. Each paid command requires a
provider wallet balance checked within 15 minutes. The planning caps reserve
2 credits each for diagnostics and each upload, 8 for development, and 55 for
confirmation, leaving 31 of the protected 100-credit independent evaluation
allowance for GPT and Claude comparisons. These caps are not provider stops.

```sh
uv run python hybrid_checkpoint_gate_v14_run.py plan
uv run python hybrid_checkpoint_gate_v14_run.py select --checkpoint-id cpt_...
# Paid commands, after selection and a fresh wallet quote:
uv run python hybrid_checkpoint_gate_v14_run.py diagnose --case post-0 --wallet-balance ... --wallet-checked-at ...
uv run python hybrid_checkpoint_gate_v14_run.py audit-diagnostics
uv run python hybrid_checkpoint_gate_v14_run.py upload-dev --wallet-balance ... --wallet-checked-at ...
uv run python hybrid_checkpoint_gate_v14_run.py submit-dev --wallet-balance ... --wallet-checked-at ...
uv run python hybrid_checkpoint_gate_v14_run.py report-dev
uv run python hybrid_checkpoint_gate_v14_run.py upload-confirm --wallet-balance ... --wallet-checked-at ...
uv run python hybrid_checkpoint_gate_v14_run.py submit-confirm --wallet-balance ... --wallet-checked-at ...
uv run python hybrid_checkpoint_gate_v14_run.py report-confirm
```

Run `diagnose` once for each of `post-0`, `post-1`, `break-0`, and `break-1`.
The unkeyed diagnostic API is fail-closed after an ambiguous receipt; uploads
and evaluations use deterministic SDK idempotency keys.

## Offline checks

```sh
uv run python -m unittest tests.test_hybrid_checkpoint_gate_v14 -v
uv run python - <<'PY'
import tempfile
from hybrid_checkpoint_gate_v14.spec import build_spec
from hybrid_checkpoint_gate_v14.packaging import stage_runtime, runtime_digest

for stage in ("dev", "confirm"):
    with tempfile.TemporaryDirectory(prefix="pool-v14-gate-") as folder:
        root = stage_runtime(folder, stage=stage)
        print(stage, len(build_spec(stage).tasks), runtime_digest(root))
PY
```

The tests use fake Trajectory clients and local physics. They submit no cloud
calls. A later paid evaluation should audit development first, then create
the separately staged confirmation spec only if the development run and
wallet check pass.
