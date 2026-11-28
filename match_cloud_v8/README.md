# Guarded direct-match evaluation

This immutable runtime evaluates the deployed step-49 Qwen checkpoint
`dpy_03a842c9aa154fc48ab6e6334adb1896` against Claude Sonnet 5.5 and
GPT-6.1 Sol. It reuses the exact 50 frozen post-break rack snapshots from the
v6 direct-match spec, with each opening played once from each actor seat. Both
players receive the same league-v4 full-game observation and v3 shot system
prompt. The shot parser, 8-ball rules, native `match_result` grader, and
generation options are unchanged from v6.

The one physics change is the `physics_v8.guard` cushion contact guard. A
separating cushion event applies no impulse and does not count as a legal rail
contact; approaching events use Pooltool's original Stronge solver. The
original v6 engine bytes are retained at
`physics_v2/_v8_original_engine.py`, and `physics_v2/engine.py` is the shim
that routes the existing game imports to the guard. The live `play/server.py`,
`physics_v2/engine.py`, `league_v8`, and the v6 runtime are not edited by this
spec. The staged `play/server.py` is byte-for-byte equal to v6.

The runtime digest is
`192681b88d94d9041bd6f322980747c87a37d698a16f666468ce13d6c287da22`.
The launcher refuses changed runtime bytes or a different Qwen deployment.

From the repository root:

```sh
uv run python match_cloud_v8_run.py check
uv run python match_cloud_v8_run.py diagnose --seat 0
uv run python match_cloud_v8_run.py diagnose --seat 1
uv run python match_cloud_v8_run.py status
uv run python match_cloud_v8_run.py upload
uv run python match_cloud_v8_run.py eval
uv run python match_cloud_v8_run.py report
```

`upload` and `eval` require both one-game diagnostics to finish with native
`ENV_DONE` grades. Cloud IDs are saved in `.trajectory-match-v8-state.json`.
Each write uses a stable idempotency key. `report` checks all 100 native grades
per run, game identities and frozen openings, completion status, model and
generation options, runtime hash, winner-reward agreement, and eight-ball
endings before interpreting the score.

## Completed comparison

Both 100-game evaluations completed with native `ENV_DONE` grades and zero
failed rollouts. Deployed step-49 Qwen won
[79/100 against Claude Sonnet 5.5](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_a2a19ac6edab4430af5ce5bcf7176a64/trajectories)
(50-rack bootstrap 95% interval 70–87%) and
[74/100 against GPT-6.1 Sol](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_ec4130d5661444759483be1297e8e170/trajectories)
(67–81%). The paired Qwen win-rate difference versus Claude minus versus GPT
is +5 points, with a 50-rack interval of −8 to +17 points.

The unguarded v6 matches scored 88/100 and 73/100. Identical initial Claude
prompts produced different first physical shots in 44 of the 50 Claude-first
openings across the two runs, before physics was applied. The score difference
therefore does not isolate the guard's effect. `RUNS.md` records the full
ending audit and paired comparisons.
