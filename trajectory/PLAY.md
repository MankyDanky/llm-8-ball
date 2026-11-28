# Play against the trained pool bot

From the `trajectory/` directory, run:

```bash
uv run python -m play.model_control start
```

The command checks the `sf-hackathon` organization, reuses the existing v19
step-5 test deployment when available, waits until it is ready, and opens
[the local game](http://127.0.0.1:8769). The server uses full v3 shot controls
and the `prompt-v14` observation. If an exact game server is already listening
on port 8769, the command prints its URL without starting a duplicate.

This is the selected **exploratory v19 checkpoint**, not a promoted production
model. It is checkpoint `cpt_ff4479c7-e765-4c12-bf24-a89ea3a74ade` from run
[`trn_bf507f67e88d44cfa756f441167c1ae3`](https://platform.trajectory.ai/sf-hackathon/models/trn_bf507f67e88d44cfa756f441167c1ae3).

Trajectory bills this deployment for inference tokens, with no hourly charge
while it is idle. The verified test endpoint is left available so the game can
connect immediately; playing a bot turn uses inference tokens.

Press Ctrl+C to close the local game. To remove its cloud test deployment too:

```bash
uv run python -m play.model_control stop
```

Run `start` again later to create a new test deployment. `stop` verifies the
exact checkpoint and test role before removal and refuses to remove an
endpoint while a Claude/GPT evaluation is using it. Check the current endpoint with
`uv run python -m play.model_control status`.
