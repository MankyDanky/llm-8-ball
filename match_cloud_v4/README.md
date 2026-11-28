# Paired post-break match benchmark

This benchmark compares a fixed deployed Qwen checkpoint with Claude Sonnet 5.5 and GPT-6.1 Sol over 50 table states, with each model playing first once per state. It keeps the v3 shot schema, six-pocket Pooltool physics, and `Game` rules. Both sides receive the same prompt and choose angle, power, spin, elevation, calls, and ball-in-hand placement when available.

The [snapshot generator](snapshots.py) simulates seeded, varied legal breaks. It saves the first outcome for each seed that does not scratch or pocket the 8. [snapshots.jsonl](snapshots.jsonl) is frozen in the Docker image; every reported match includes its opening-state SHA-256. There are 50 distinct openings with 14–16 balls, all reproducible from the generator. Games start at the first regular shot with an open table and no ball in hand. The actor plays first in seat 0; Qwen plays first in seat 1.

This measures regular-game play independently of the repeatable 8-on-break result in the v3 direct-match spec. It does not measure break quality. An invalid JSON shot forfeits the match for either model. A truncated response or environment error is ungraded. An unfinished match at 80 shots scores 0.5. The report rejects incomplete runs, duplicate or missing seat pairs, mismatched opening hashes, and inconsistent terminal winners.

Run after verifying the intended Qwen deployment:

```sh
uv run python match_cloud_v4_run.py diagnose --deployment-id dpy_...
uv run python match_cloud_v4_run.py status
uv run python match_cloud_v4_run.py upload --deployment-id dpy_...
uv run python match_cloud_v4_run.py eval
uv run python match_cloud_v4_run.py report
```

The diagnostic command starts one managed game in each seat order. Wait for both to finish successfully before uploading and evaluating.

`match_cloud_v4_run.py` keeps this benchmark's prompt, physics, and rule files
frozen when uploading for a new checkpoint. Only the deployment ID changes.
After both new model evaluations finish, use `match_cloud_v4_compare.py` to
check the same runtime content hash and compare paired Qwen outcomes with the
step-49 Claude/GPT baselines.
