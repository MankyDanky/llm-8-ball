# Two-probe Qwen pilot

Four Trajectory diagnostics and both same-runtime specs completed. The [75-state step-49 baseline](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_9120d2e550c64a2a8959633d6c8e2e4e/trajectories) completed with 75 native grades, zero failures, 74 valid final shots, and mean reward 0.4956. Its [full transcript audit](../decision_probe_v2_baseline_report.json) passed. The [five-step pilot](https://platform.trajectory.ai/sf-hackathon/models/trn_315602968da747ada47f4893276da893) succeeded on 2026-11-26 with 101/101 native training grades, 10 used reward-varying groups, and five optimizer metrics. Its 15-state exploratory validation declined from 0.406 to 0.236. The [final-checkpoint 75-state evaluation](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_b47d81f09fef4bb9b88735dc839411bf/trajectories) completed 75/75 native grades with zero failures. The [strict paired audit](../decision_probe_v2_checkpoint_report.json) found 0.467000 mean reward on 60 untouched states versus 0.484833 for step 49, a −0.017833 difference with 95% interval −0.160000 to +0.123833. The predeclared improvement gate failed. The checkpoint is not promoted and its full-game gate was not submitted.

## Protocol and grade

The training harness calls the same `decision_v12.probe.ProbeSession` methods as the playable two-probe interface: system/user prompt, probe 1, immediate guarded-physics feedback, probe 2, immediate feedback, then an unrestricted full-control v3 final JSON shot. Every probe and the final shot starts from the same original table. Probes do not consume the shot or show the eventual winner. A single final completed game against the pinned step-49 deployment produces the native decision-v11 reward. `grade_first_probe=False` is mandatory; the earlier calibration-only first-probe full-game counterfactual is absent from training. The frozen deployment plays both seats after the actor's final shot.

The actor has three managed policy turns and one native `ENV_DONE` reward component. Its reward explanation records exact probe transcripts, guarded events, final game result, source state hash, and frozen trajectory/usage. `decision_probe_v2_train.audit.audit_case` replays all three turns and final guarded physics, checks v11 reward algebra, and confirms exactly one frozen final-game continuation.

## State independence

The v10 frozen source has 750 train and 75 test states. R2 and r8 two-probe calibration used **test IDs 0–14**, one of each 15 scenarios. Those 15 are exploratory. Test IDs **15–74** have 60 unique source IDs and state hashes, with four complete 15-scenario cycles and no overlap with IDs 0–14.

The two uploaded specs use the same staged runtime. The pilot spec has 750 train states and **only test IDs 0–14** for its initial and step-5 validation rounds. The held-out eval spec has the same 750 train states and all 75 test states; its reports label IDs 0–14 exploratory and compute the paired checkpoint gate only on IDs 15–74. Training never sees those 60 through validation.

## Hard limits and stop/go

The RL pilot is GSPO, exactly **5 optimizer steps**, batch size 2, group size 4, concurrency 12, learning rate `1e-5`, and 15 validation tasks at steps 0 and 5. The launcher pins the frozen deployment, source checkpoint, runtime digest, cloud runtime content hashes, model, organization, and exact task commands. A native 75-game step-49 baseline is required before the pilot. Four base-model diagnostics check build/format; they do not validate the trained checkpoint.

The prior cancelled v11 run generated **742 trajectories across sampling steps 0–5**. Successful five-step Trajectory runs have sampling summaries only for **steps 0–4**; the held-out validation report still has entries at steps **0 and 5**. The cost gate deliberately includes the extra historical sampling window, then budgets 1.5× the 742 count: **1,113 training trajectories**, plus 30 validation, 150 baseline/checkpoint evaluation, and four diagnostics, for a **1,297 future rollout allowance**. It prices those at the observed r8 per-task managed charge plus separately estimated deployment tokens, adds an optimizer allowance, triples the resulting estimate, and keeps a $325 reserve under the original $1,000 credit ceiling. Run the gate again immediately before each submission because posted charges can change. The r8 native gate must be passed. An audited teacher comparison is displayed when available; the five-step pilot does not depend on search winning.

`pilot-report` checks all generated training trajectories from sampling windows 0–4, native `ENV_DONE` grades, reward components, exact attempted/completed counts, both 15-state validation rounds at steps 0 and 5, and per-window flat versus used groups. It marks signal sufficient only if at least 10 non-flat groups were used overall, at least three sampling windows contributed used groups, and at least 20% of completed groups were used. Sampling windows do not map one-to-one to optimizer updates: a completed two-step Trajectory reference used eight groups from its first window and none from its final spillover window. The reporter separately requires all five optimizer metrics and a successful run. A step-5 checkpoint evaluation is blocked if this signal gate fails.

The later paired decision-level checkpoint gate requires an independent-60 mean gain of at least **0.03**, a positive lower bound from 20,000 seeded paired bootstrap resamples, and no increase in invalid final shots. This is evidence about one-shot decisions with the two-probe dialogue; it is not a full-game promotion gate. A separate [v14 full-game gate](../decision_probe_game_gate_v14/README.md) is staged offline with fresh paired racks, both seats, identical two-probe inference for the baseline and candidate, and a pinned one-shot step-49 opponent. It will be submitted only if the pilot yields an eligible checkpoint and passes its budget gate.

## Commands

All commands run from the 8-ball workspace root. `plan`, tests, and `cost-gate` create no cloud resources:

```bash
uv run python decision_probe_v2_train_run.py plan
uv run python -m unittest tests.test_decision_probe_v2_train -v
uv run python decision_probe_v2_train_run.py cost-gate
```

Cloud actions, in order and only after review:

```bash
uv run python decision_probe_v2_train_run.py diagnose
uv run python decision_probe_v2_train_run.py upload
uv run python decision_probe_v2_train_run.py baseline
uv run python decision_probe_v2_train_run.py report --which baseline
uv run python decision_probe_v2_train_run.py pilot
uv run python decision_probe_v2_train_run.py pilot-report
uv run python decision_probe_v2_train_run.py checkpoint-eval --checkpoint-id cpt_...
uv run python decision_probe_v2_train_run.py report --which checkpoint --checkpoint-id cpt_...
```

`status` is read-only. `diagnose`, `upload`, `baseline`, `pilot`, and `checkpoint-eval` check the live budget first. The launcher stops on identity drift, missing native rewards, incomplete games, changed runtime content, over-budget projection, or an incomplete/flat pilot.
