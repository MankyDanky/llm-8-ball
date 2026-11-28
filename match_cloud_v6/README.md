# League-prompt full-match evaluation

This frozen runtime evaluates a deployed Qwen checkpoint against Claude Sonnet
5.5 and GPT-6.1 Sol on 50 distinct, physically simulated post-break openings.
Each opening is played in both seat orders. Both models receive the exact
`league_v4.harness.observation(game, shot_number)` text used for the v6 league
training run, preceded by the same v3 shot system prompt. The observation
includes the current shot number, seat, both target groups, remaining group
ball counts, cue placement, full table state, and all continuous shot controls.
Shots and outcomes use the playable Pooltool `Game` and v3 parser. The managed
actor is Claude or GPT; the fixed deployment is Qwen. Native `match_result`
rewards are scored from the managed actor's perspective, so the report converts
them to Qwen wins only after checking all 100 `ENV_DONE` trajectories, grades,
openings, seats, and the frozen runtime hash.

`play/server.py` in this directory also contains the **opt-in** playable
inference mode. Its default `bot_prompt=shot` keeps the existing bot request
unchanged. With `shot_spec=v3` and `bot_prompt=league-v4`, the bot's user message
is exactly the league training observation. The HTTP handler captures that
message under the game lock before model inference, so New Game cannot change
the in-flight prompt. The repository's live `play/server.py` was left untouched
while its bytes are part of the active league-v6 training spec; copy this
staged version into the live app only after the training uploader no longer
needs that exact source digest.

From the repository root, after a checkpoint has been deployed:

```sh
uv run python match_cloud_v6_run.py check
uv run python match_cloud_v6_run.py diagnose --deployment-id dpy_...
uv run python match_cloud_v6_run.py status --deployment-id dpy_...
uv run python match_cloud_v6_run.py upload --deployment-id dpy_...
uv run python match_cloud_v6_run.py eval --deployment-id dpy_...
uv run python match_cloud_v6_run.py report --deployment-id dpy_...
```

The diagnostic command can use `--seat 0` or `--seat 1` to respect organization
concurrency limits. `upload` and `eval` require both one-game diagnostics to
finish with native `ENV_DONE` grades. All writes have stable idempotency keys;
IDs are saved per deployment in `.trajectory-match-v6-state.json`. The runner
checks the organization is `sf-hackathon` before any cloud call. `check` is
local-only and verifies the immutable runtime content hash.

Once the live playable server can be updated, the inference mode is:

```sh
cp match_cloud_v6/play/server.py play/server.py
uv run python play/server.py --deployment-id dpy_... --shot-spec v3 \
  --bot-prompt league-v4 --port 8767
```

The existing shot-only prompt remains the default when `--bot-prompt` is omitted.
