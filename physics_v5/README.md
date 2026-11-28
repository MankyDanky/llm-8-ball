# Shot observation v5 (offline A/B candidate)

This is an isolated prompt and geometry experiment. It uses the **exact** 12,000
training and 300 held-out shot states from `physics_v4/tasks.jsonl`, the same
`physics_v3.schema.parse_shot` full-control action format, the same Pooltool
transitions, and the same `physics_v3.reward.grade_shot` scoring. The policy
still chooses every legal angle, power, spin, elevation, ball-in-hand placement,
called ball and pocket, or safety.

The v5 observation sorts cue then numbered balls, shows at most six advisory
geometry hints, and excludes impossible straight-line cuts, ghost positions
outside the playable cloth, and any direct hint whose cue or object lane is
blocked by a stationary ball. Every ball-in-hand hint includes its own legal
cue position; blockers are checked from that position. When no clear direct
hint is available, the complete table and action description remain in the
prompt, including bank, kick, and safety choices.

`spec.build_spec()` constructs the Trajectory manifest locally.
`packaging.stage_runtime(destination)` builds its Docker context locally. Neither
function uploads a resource or changes an existing v3/v4 spec.

The idempotent launcher is `physics_v5_run.py`. It records operations in its
own `.trajectory-physics-v5-state.json` and checks the `sf-hackathon`
organization. Start with `plan`, then run diagnostics on train and test task 0,
upload, and evaluate a verified checkpoint:

```sh
uv run python physics_v5_run.py plan
uv run python physics_v5_run.py diagnose --split train --task-id 0
uv run python physics_v5_run.py diagnose --split test --task-id 0
uv run python physics_v5_run.py upload
uv run python physics_v5_run.py eval --source-training-id trn_... --checkpoint-id cpt_...
uv run python physics_v5_run.py status
```

After a complete 300-state evaluation and two clean diagnostics, optional
`train --source-training-id trn_... --checkpoint-id cpt_... --steps 25`
starts fresh GSPO optimizer state from the verified weights. The launcher does
not resume optimizer state across different spec versions.

Before training on v5, evaluate the same committed Qwen checkpoint at
temperature zero on all 300 v4 and v5 held-out tasks with the same generation
options. Audit native `ENV_DONE` counts, schema validity, fouls, legal called
pots, and paired reward by phase and ball-in-hand mode. A prompt-only A/B can
reject a severe regression but cannot by itself prove that v5 is easier to
train: the checkpoint learned the old wording. If the result is viable, run a
small, costed v5 training pilot from the same source weights and compare its
held-out shots and balanced full-game win rate before diverting the long run.
