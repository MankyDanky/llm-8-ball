# Optional v19 versus Claude/GPT complete-game gate

This gate answers how the selected v19 Qwen plays against Claude Sonnet 5.5
and GPT-6.1 Sol. It runs only after the selected checkpoint has a completed,
native-valid 16-game fresh full-game development screen against the playable
step49 bot. A mixed result against the training parent does not block this
descriptive comparison.

Each model plays four fresh varied-break development racks and 25 different
confirmation racks, always in both seats. The actor is Claude or GPT; the
fixed Qwen checkpoint is served from an isolated, pinned test deployment. Both
receive prompt-v14, full v3 angle/power/spin/elevation/cue placement/called
shot controls, 4096 output tokens, and the same 80-shot guarded Pooltool game.
The managed model's native win/draw/loss reward is replayed shot by shot from
both model transcripts. Reports show Qwen score, wins, fouls, invalid shots,
seat splits, and a paired-rack bootstrap interval for each external model.

Offline plan:

```sh
uv run python -m v19_external_ai_gate_run plan
```

After the v19 fresh full-game development report passes its validity screen:

```sh
uv run python -m v19_external_ai_gate_run deploy-candidate --paid
uv run python -m v19_external_ai_gate_run status-candidate
# Wait until the isolated test deployment is DEPLOYED.
uv run python -m v19_external_ai_gate_run upload-dev --paid
uv run python -m v19_external_ai_gate_run eval-dev --model claude --paid
uv run python -m v19_external_ai_gate_run eval-dev --model gpt --paid
# Evaluations run detached. Once both complete:
uv run python -m v19_external_ai_gate_run report-dev --model claude
uv run python -m v19_external_ai_gate_run report-dev --model gpt
# Only after both development reports are native-valid:
uv run python -m v19_external_ai_gate_run upload-confirm --paid
uv run python -m v19_external_ai_gate_run eval-confirm --model claude --paid
uv run python -m v19_external_ai_gate_run eval-confirm --model gpt --paid
uv run python -m v19_external_ai_gate_run report-confirm --model claude
uv run python -m v19_external_ai_gate_run report-confirm --model gpt
# After every submitted evaluation is terminal and complete reports are saved:
uv run python -m v19_external_ai_gate_run undeploy-candidate --paid
```

The development fixtures hash to
`4ce23abe61f51b524672ed26ac2025231e847dc4480ca91d886f3b7536fed06a`;
confirmation hashes to
`1072b76d79d9b7de54d31e2fdf8d905f1e72402d5925a2c788f40e839e82944f`.
The offline audit checked 76,622 earlier JSONL rows and 79 JSON files,
including all v19 full-game racks, for seed, table-state, and geometry overlap.
Only one cohort is packaged in each runtime.

The historical model costs were 8.08 credits per 100 Claude games and 5.80
per 100 GPT games under the prior minimal-reasoning match. With a 4× price
factor and Qwen deployment allowance, this gate projects 4.73 credits for
development and 29.57 for confirmation. Separate caps cover uploads (2 each)
and the isolated deployment (2); the total posted-bill cap is 50 credits.
Actual charges are checked before later submissions. These are planning caps;
Trajectory does not automatically stop a run at a dollar limit.

The 8-game development result is a wiring and cost screen. Interpret model
strength from the 50-game native confirmation per opponent and its paired-rack
interval, with the sample size and uncertainty stated explicitly.
