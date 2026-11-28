# Post-break safety and position pilot candidate

This [Trajectory spec](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_a1c16958ded947b48f831ef25f51fe74)
is uploaded and ready; it has not been used for an optimizer run. It selects the 12 safety and 12 position training
states, plus four of each held-out test state, from the frozen
`diverse_collection_v1` collection. `selection.json` pins each original split,
source task ID, scenario, and `state_sha256`, together with the original
`tasks.jsonl` digest. No new tables or witness shots are generated. The v1
break states are excluded from this candidate because the v13 native sample
screen found deterministic break actions; that result does not establish that
the post-break states have sufficient training signal.

The actor receives `physics_v3.prompt.SYSTEM_PROMPT` and
`prompt_v14.observation` of the current public game table. The v14 advisory
shows optional physically checked side-spin, safety, and pot examples. The
full playable v3 JSON action is available: free aim angle and power, side/top
spin, elevation, called ball/pocket or safety, and cue placement when the
rules allow it. The advisory does not constrain action selection.

`diverse_collection_v4.harness` imports the **corrected**
`diverse_collection_v3.reward.grade_response` without changing its score or
physics. It replays the actor's first shot through the guarded playable
`Game.play` path. Invalid JSON and first-shot fouls score zero. For clean
first shots, the fixed 24-simulation search policy plays both seats to a
winner, subject to the 40-shot continuation cap. Native reward is 0.90 times
the completed-game win plus 0.10 times physical tactical quality. A solver
error or continuation-cap failure ends as ungraded `ERROR`; a model response
cut off at its token limit ends as ungraded `TRUNCATION`. Finished shots,
including poor or invalid ones, end as `ENV_DONE` with an explicit grade.

The staged Docker context includes v13 and v14 prompt modules, the corrected
v3 reward, the frozen v1 source rows and selection manifest, and their
guarded physics dependencies. It excludes `selection_witnesses.json` and all
offline audit reports. The task names, tags, and reward log retain the
original source identity for audit; the actor message contains only the
public table and shot rules.

To inspect the spec and package locally:

```sh
uv run python -m unittest tests.test_diverse_collection_v4_spec -v
uv run python - <<'PY'
import tempfile
from pathlib import Path
from diverse_collection_v4.packaging import stage_runtime
from diverse_collection_v4.spec import build_spec
from decision_v11_run import runtime_digest

spec = build_spec()
with tempfile.TemporaryDirectory(prefix="pool-postbreak-v4-") as folder:
    root = stage_runtime(folder)
    print(spec.name, len(spec.tasks), runtime_digest(Path(root)))
PY
```

The default spec has 32 source states and one response per state. Its
`train_pairs`, `test_pairs`, and `repeats` parameters allow smaller balanced
local previews or repeated sampling on each pinned state. The separate
[`diverse_collection_v4_screen.py`](../diverse_collection_v4_screen.py)
requires four native wiring diagnostics and a bounded 32-state × eight-reply
temperature-1 [sample evaluation](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_2bf039637d2948869866d5507863e282/trajectories), now complete. Every one of its 256 responses must receive
an `ENV_DONE` native grade and match an independent guarded physics replay.
The saved sample report must pass **all** predeclared clean-shot outcome,
reward-spread, safety, spin, and schema gates.

The [strict native report](../diverse_v4_postbreak_native_sample_report.json)
passed all ten gates: 256/256 native scores, 254 valid actions, 11/24 training
states with clean reward and winner variation (six position, five safety),
physical clean defensive leaves in eight train and two held-out states, and
useful side spin on retained pots in three train and two held-out states.
No actor response declared `intent: safety`; the defensive leaves were
measured from the resulting table, so this sample does not demonstrate that
the current model deliberately calls safety. It is a signal check, not a
trained-checkpoint or full-game improvement result.

The separate [`diverse_collection_v4_pilot.py`](../diverse_collection_v4_pilot.py)
prepares a **ten-step** GSPO pilot from the playable step-49 checkpoint. It
cannot submit training until it replays the full native screen, confirms its
saved SHA-256 and uploaded spec/runtime, sees posted positive sample and
diagnostic bills, and receives a Trajectory UI wallet balance checked within
15 minutes. The wallet gate preserves all earlier pending holds and a
70-credit pilot reserve. The cost gate prices 3,200 training attempts (20×
the 160 nominal attempts), 64 validation attempts, and a separate 10-credit
optimizer allowance at 3× the larger posted per-shot sample or diagnostic
rate. It refuses a projection above the 70-credit reserve. Training uses the
same v14 observation and full v3 shot parser; no inference prompt changes
occur at pilot submission.

```sh
uv run python diverse_collection_v4_pilot.py plan
uv run python diverse_collection_v4_pilot.py preflight \
  --wallet-balance CURRENT_TRAJECTORY_UI_BALANCE \
  --wallet-checked-at UTC_ISO8601_TIMESTAMP
# Run submit-pilot only after preflight passes and the native report is final.
```

The ten-step option makes the cloud run finite; Trajectory does **not**
provide a dollar or total-rollout autostop. The launcher's `watchdog` command
can report or cancel after a breach, but it requires an actively running
monitor. A monitor running on a laptop stops when the laptop closes. A
`recover` command can identify a previously submitted matching run after an
ambiguous SDK response without creating another cloud run. A
checkpoint still needs the independent
[`hybrid_checkpoint_gate_v14`](../hybrid_checkpoint_gate_v14/README.md)
same-prompt full-game comparison before promotion into the playable interface.
