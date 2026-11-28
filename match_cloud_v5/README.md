# Playable-aligned post-break matches

This frozen Trajectory runtime reuses the 50 opening snapshots and complete-game
harness from `match_cloud_v4`. Its v3 prompt and `Game` implementation are exact
copies of the current playable app's `physics_v3/prompt.py` and `play/server.py`.
In particular, cue placement searches the cloth if all preferred spots are
occupied, and v3 local/deployment requests use deterministic sampling and a
4096-token cap. The prompt accurately describes elevation without claiming
airborne jump shots.

The task names, 100 paired seat assignments, opening labels, grading, model
slugs, and evaluation options match v4. Upload this runtime separately for each
Qwen deployment and compare only runs whose Trajectory runtime content hashes
match. `match_cloud_v4_compare.py` checks that equality and validates every
game. This directory is packaged without README or Python caches so unrelated
local files do not change the runtime hash.

From the repository root:

```sh
uv run python match_cloud_v5_run.py check
uv run python match_cloud_v5_run.py diagnose --deployment-id dpy_...
uv run python match_cloud_v5_run.py upload --deployment-id dpy_...
uv run python match_cloud_v5_run.py eval --deployment-id dpy_...
uv run python match_cloud_v5_run.py status --deployment-id dpy_...
```

Repeat the upload and eval commands for the second deployment. The runner uses
stable idempotency keys and records each deployment's IDs in
`.trajectory-match-v5-state.json`.
