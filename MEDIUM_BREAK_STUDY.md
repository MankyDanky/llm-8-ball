# Medium reasoning sensitivity on the frozen v11 break match

`match_cloud_break_v11_medium.py` reuses the ready 100-game Trajectory spec
`bm_d8d99b64d0944de78d49c3d0f2a976b5` and its exact uploaded runtime
content hash. It never uploads or changes the v11 runtime. Both Claude Sonnet
5.5 and GPT-6.1 Sol use the same inference settings as the existing minimal
reasoning evaluations except `reasoning_effort=medium`.

First run local checks. These do not submit anything:

```sh
uv run python -m unittest tests.test_match_cloud_break_v11_medium -v
uv run python match_cloud_break_v11_medium.py check
```

When the existing minimal 100-game runs have completed, the staged cloud
commands are:

```sh
uv run python match_cloud_break_v11_medium.py smoke --model all
uv run python match_cloud_break_v11_medium.py status
uv run python match_cloud_break_v11_medium.py report --model all
uv run python finalize_medium_break_study.py
uv run python match_cloud_break_v11_medium.py budget
uv run python match_cloud_break_v11_medium.py full --model all
uv run python match_cloud_break_v11_medium.py report --model all
```

The smoke uses `val_num_tasks=2` for each model. Both models **must** receive
the same two task IDs, and each native result must pass the frozen rack, break,
winner, and reward checks. Trajectory's capped task selector chose two seat-1
tasks on different racks here, which is suitable for the smoke's integration
and cost check. The full comparison alone requires all 50 paired racks and
both seats. A smoke result is not an estimate of game skill.

The full command re-audits both smoke runs and both existing minimal runs. It
then requires posted smoke and minimal baseline costs and checks current 30-day
run billing plus 3× the larger of each model's extrapolated medium smoke cost
and its full minimal run cost, plus a $250
reserve against the user's $1000 ceiling. Of the reserve, $150 is for ongoing
training/evaluation work and $100 is margin. This is a conservative launch
gate, not a hard Trajectory dollar stop; refresh billing before launching.

Full reports require exactly 100 native `ENV_DONE` grades per model, exact
model/spec/runtime/options, all 50 rack seeds in both seats, and the frozen
v11 winner, eight-ball, rack geometry, and foul checks. They compare medium
to minimal on identical task IDs and report a paired-rack bootstrap interval
for the actor score difference. The new run IDs live only in
`.trajectory-match-break-v11-medium-state.json`; smoke and full submissions
have distinct deterministic idempotency keys.
`finalize_medium_break_study.py` saves the native audited paired comparison to
`medium_break_study_report.json`. If itemized full-run billing posts later, run
it with `--billing-only` to refresh costs without re-reading trajectories.
