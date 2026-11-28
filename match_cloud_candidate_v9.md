# Selected-candidate guarded direct matches (v9)

`match_cloud_candidate_v9_run.py` compares an existing test deployment of the
final gate's selected Qwen checkpoint with Claude Sonnet 5.5 and GPT-6.1 Sol.
It creates a separate versioned benchmark; the completed v8 benchmark, its
runtime, and the playable bot remain untouched.

The v9 benchmark uses the **exact v8 runtime bytes** (frozen local digest
`192681b88d94d9041bd6f322980747c87a37d698a16f666468ce13d6c287da22`).
That keeps all 50 post-break snapshots, both actor seats, league-v4 observation,
v3 system prompt and shot parser, guarded Pooltool cushion physics, 8-ball
rules, native `match_result` grader, and Claude/GPT inference options. Only
the Qwen deployment task variable changes. The v9 name and task labels prevent
confusing this candidate benchmark with the step-49 v8 benchmark.

## After the final gate

Complete the final gate's baseline and candidate evaluations and audit both
200-game runs first. Select and deploy the candidate checkpoint separately as
an existing **test** deployment. The runner reads the candidate frozen in
`.trajectory-final-gate-v10-state.json`; `--training-id` and `--checkpoint-id`
can be supplied to check the operator's intended IDs against that selection.

From the repository root, replace `dpy_...` with the candidate deployment ID:

```sh
uv run python match_cloud_candidate_v9_run.py check
uv run python match_cloud_candidate_v9_run.py verify --deployment-id dpy_...
uv run python match_cloud_candidate_v9_run.py diagnose --deployment-id dpy_... --seat 0
uv run python match_cloud_candidate_v9_run.py diagnose --deployment-id dpy_... --seat 1
uv run python match_cloud_candidate_v9_run.py status --deployment-id dpy_...
uv run python match_cloud_candidate_v9_run.py upload --deployment-id dpy_...
uv run python match_cloud_candidate_v9_run.py eval --deployment-id dpy_...
uv run python match_cloud_candidate_v9_run.py report --deployment-id dpy_...
```

`check` is offline. `verify` is read only: it checks the organization, project,
source training run, committed checkpoint and step, deployment status/role,
model, and both final gate runs with their native 200-game audit. `diagnose`,
`upload`, and `eval` repeat that verification before submitting anything.
`upload` and `eval` require native `ENV_DONE` diagnostics in both seats.

The launcher stores IDs in `.trajectory-match-candidate-v9-state.json`, bound
to the selected training run, checkpoint, deployment, project, model, and
runtime digest. Stable idempotency keys protect upload and each model eval on
retry. If a diagnostic submission loses its receipt, the launcher stops so the
run can be inspected instead of submitting a duplicate.

`report` checks all 100 unique native game grades per actor model, their
opening/seat identities, frozen snapshot hashes, terminal endings, winner and
reward agreement, run options, project, spec version, and runtime identity.
It reports Qwen wins, opponent wins, draws, match score, and the paired-rack
bootstrap interval. The runner has no deployment creation, training, or
promotion command.

The uploaded runtime's remote content hash must also match the completed v8
guarded benchmark (`bm_d7488e2fe854411ea2e41b34d2946abc`), so an uploaded
benchmark with the right labels but different game files cannot be reported.
