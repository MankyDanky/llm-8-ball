# Same-prompt full-game checkpoint promotion gate

This is a **local-only staged gate** for a possible model trained with the
`diverse_collection_v3` reward and `prompt_v13` observation. It has not been
uploaded, evaluated, or used to change the playable bot. The candidate's
checkpoint ID must be pinned before any cloud evaluation. The comparison
opponent is the exact playable Qwen step-49 checkpoint
`cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0`, deployed as
`dpy_03a842c9aa154fc48ab6e6334adb1896`.

Both players see the same `physics_v3.prompt.SYSTEM_PROMPT` and
`prompt_v13.observation(game, shot_number)` on every turn. Both use the
unrestricted v3 action JSON and guarded Pooltool `Game.play` transition.
The actor's managed `policy` call and frozen deployment call both send
temperature 0, top-p 1, and 1,024 output tokens. The managed evaluation
sets `reasoning_effort="off"`, and both per-shot calls set
`disable_thinking=True`.
Only the model weights and game seat differ. Native win/draw/loss, rather
than shot-level shaping, is the comparison score.

The pinned opening files contain fresh, hash-disjoint physical positions:

| Stage | Post-break racks | Varied-break racks | Both seats | Purpose |
| --- | ---: | ---: | ---: | --- |
| Development | 4 | 4 | 16 games | Wiring and cost calibration; no promotion decision |
| Sealed confirmation | 50 | 50 | 200 games | Independent checkpoint decision |

Development JSONL SHA256:
`0f535a2a9b8f8b1299a5a23fa0a861b440c9281ac88cbfa18a595da7d9523d39`.
Confirmation JSONL SHA256:
`a4092efa8e23bd5cf7871af0c3da307bfe248aa88d6d2d20d8a13ebbbb5c7675`.
The fixture verifier rejects duplicate seed, state, or ball-geometry hashes
within these files or against prior local physical datasets. Each staged
runtime contains only its own cohort's opening file, so development runs
cannot access confirmation racks.

The [report](report.py) requires all 200 confirmation games to finish with
native `ENV_DONE`, one unique trajectory and native outcome per task, exact
checkpoint and evaluation options, the pinned cloud runtime hash, and a
turn-by-turn replay of both native model transcripts through the guarded
game. It pairs both seats by rack and bootstraps 100 rack scores. The
predeclared promotion rule requires its 95% lower confidence bound to exceed
0.5, each seat and opening cohort to score at least 0.5, no more invalid
candidate actions than frozen actions, and at most four 80-shot draws.
Development results cannot pass the promotion rule. Passing this gate is
evidence for a playable model switch; it does not itself switch the server.

## Offline verification

```sh
uv run python -m hybrid_checkpoint_gate_v13.openings verify
uv run python -m unittest tests.test_hybrid_checkpoint_gate_v13 -v
```

The tests check exact actor/frozen request parity, v13 observations in both
seats and both opening kinds, guarded staged runtime imports, fixture
isolation, native-turn replay rejection on a changed prompt, and strict
promotion result handling. They use fake Trajectory clients and local physics;
they submit no cloud work.

## Future cost and submission gate

The prior 200-game managed prompt evaluation cost about **$17.38** in posted
run charges. At that rate, 216 development and confirmation games would
project about **$18.77** for managed actor calls, before diagnostics and any
separate frozen-deployment charges. A planning allowance of **$100** covers
roughly a 3× execution overrun, another 50% for deployment billing, and a
small diagnostic margin. This is a provisional ceiling, not a provider-side
dollar stop. It belongs within the existing **$100 future-evaluation hold**
in the wallet plan; it is not additional available credit. A paid launcher
must check the live wallet, pending bills, candidate checkpoint identity,
and a measured native diagnostic cost before upload or submission. If the
allowance no longer fits the reserved wallet balance, the gate remains local.

The two specs are assembled with
`hybrid_checkpoint_gate_v13.spec.build_spec("dev")` and
`build_spec("confirm")`; the isolated runtime is built with
`hybrid_checkpoint_gate_v13.packaging.stage_runtime(destination, stage=...)`.
No upload or eval launcher is included. Future submission should run the
development cohort first, audit it with `report.read_run`, then upload the
confirmation cohort using its separate runtime. Pin the candidate checkpoint
and cloud runtime content hash when calling `read_run`.
