# Offline v7 full-game observation gate

This package evaluates `physics_v7.prompt` in the **learner seat only** on the
same 40 held-out `league_v4` post-break openings in both seat orders (80 games).
The frozen opponent always receives the v4 observation. Game creation, Pooltool
transitions, action parsing, opponent policy, 80-shot limit, shot quality, and
win/loss-dominant reward come from `league_v4` unchanged.

`build_pair(deployment_id="dpy_...")` returns two test-only Trajectory specs:

| Spec | Learner observation | Test tasks |
| --- | --- | ---: |
| `eight-ball-post-break-league-v7-v4-control` | exact v4 | 80 |
| `eight-ball-post-break-league-v7-observation` | v7 | 80 |

Both specs use **one staged Docker context**, so compare them with the same
step-49 checkpoint actor, same frozen step-49 opponent deployment, and same
generation options. Each task has the same episode ID and paired seat in both
specs. The only differing task-command argument is `--learner-prompt v4` versus
`v7`.
Match rewards retain the names `league_v4_reward` and
`league_v4_match_outcome` for existing metric readers.

The stage function copies the frozen `match_cloud_v5` server and v3 physics
sources; these currently byte-match the playable source and include its cue
fallback. This makes the two new specs directly comparable even if the old
uploaded v4 runtime preceded that rare fallback fix. Historical v4 aggregate
scores should be interpreted with that transition difference in mind. Neither
spec trains a model, uploads anything, or changes the playable game.

Local checks:

```sh
uv run python -m unittest tests.test_v7_prompt tests.test_league_v7 tests.test_league_v7_run -q
uv run python league_v7_run.py check
uv run python - <<'PY'
import tempfile
from league_v7.packaging import runtime_digest, stage_runtime
from league_v7.spec import build_pair

with tempfile.TemporaryDirectory() as folder:
    stage_runtime(folder)
    control, candidate = build_pair(deployment_id="dpy_example")
    print("runtime_sha256", runtime_digest(folder))
    print(control.name, len(control.tasks))
    print(candidate.name, len(candidate.tasks))
PY
```

The versioned runner pins the runtime hash, Qwen 35B step-49 checkpoint,
frozen step-49 opponent, and v4 evaluation settings (`reasoning_effort=off`,
temperature 0, 1,024 tokens per turn, 81,920 per game, 200 turns, 7,200-second
timeout). It checks the Trajectory organization and checkpoint ownership. Its
upload/evaluation calls are idempotent and recorded in
`.trajectory-league-v7-state.json`; running `check` creates no cloud resources.
When evaluation slots are available, run:

```sh
uv run python league_v7_run.py upload
uv run python league_v7_run.py eval --variant v4
uv run python league_v7_run.py eval --variant v7
uv run python league_v7_run.py status
```

For the gate, evaluate both specs with complete native grades at identical
sampling settings. Compare wins, invalid actions, truncations, fouls, and
outcomes by `(opening seed, learner seat)` before using v7 for training or
promoting the prompt to the playable app. A v4-trained checkpoint can respond
differently to the richer v7 observation even though the action schema is
unchanged.

After both 80-game evaluations complete, audit and compare their native grades
with:

```sh
uv run python league_v7_report.py evr_v4_control evr_v7_treatment
```
