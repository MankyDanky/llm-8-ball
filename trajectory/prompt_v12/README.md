# Open-table hint coverage (offline variant)

`prompt_v12.coverage.observation(game, shot_number)` keeps the existing
league-v4 match header, v3 JSON shot controls, all ball positions, rule text,
and Pooltool transitions. It changes only the advisory direct-pot rows on a
regular, open table. The first pass takes the highest-ranked ball/pocket row
for **every** legal ball; remaining rows use the current planner order. The
normal 12-row budget expands only when more than 12 balls are legal (at most
14 on a normal rack). Break and assigned-group prompts are byte-for-byte
unchanged.

This module is opt-in and local. No live server, uploaded benchmark, training
run, or deployment imports it. A future evaluation should compare it against
the current prompt on paired game states before using it for training.

Offline verification:

```sh
uv run python -m unittest tests.test_prompt_v12_coverage -v
uv run python -m prompt_v12.audit
```

The [reproducible audit](audit_report.json) of 100 frozen open-table training
states found that the current 12 globally ranked rows omit at least one legal
ball in **100/100** states, with 632 omitted ball instances total. The coverage
variant lists one advisory row per legal ball. Its open-table prompt is only
67.65 characters longer on average (range −47 to +178 characters); these are
character counts, not model-token counts. Across 199 regular ball-in-hand
training states, 474/2,178 original hint rows lack an explicit suggested cue
location. The variant does not change those ball-in-hand semantics. Prior
prompt changes reduced same-checkpoint full-game performance, so this coverage
change still requires a guarded, paired same-checkpoint full-game evaluation.
