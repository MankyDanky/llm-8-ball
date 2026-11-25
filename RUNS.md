# Trajectory run record

Organization: `sf-hackathon`  
Project: [eight-ball-shot-selection](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5)  
Model: `Qwen/Qwen3.5-4B` with reasoning effort off and 128 output tokens per turn.

| Stage | Result |
| --- | --- |
| One-task [diagnostic](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_2d288d7101144aca949b453812752cef/trajectories) | Completed, `ENV_DONE`, reward 1.0 |
| [Spec version](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_366a479c81ad4076b6543592761b8f53) | Ready; 64 train tasks, 16 held-out tasks |
| [Base evaluation](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_523e07b3d1ed47b3944140ffdc9a96fb/trajectories) | Mean reward 0.54202975; 16 scored, 0 failed |
| [Training](https://platform.trajectory.ai/sf-hackathon/models/trn_8e907dfe6cc94474bf986d0bb26f3fd8) | Succeeded, 3 optimizer steps; final checkpoint `cpt_40697b05-f040-4cfd-b332-7737f32d8868` |
| [Checkpoint evaluation](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_f68f236176a84d61a87eafdc0df35fbc/trajectories) | Mean reward 0.6479845; 16 scored, 0 failed |

[Compare the two evaluations](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/evaluation/bm_366a479c81ad4076b6543592761b8f53?run=evr_523e07b3d1ed47b3944140ffdc9a96fb&run=evr_f68f236176a84d61a87eafdc0df35fbc).

The observed mean reward increase is 0.10595475 on one 16-task held-out evaluation. Sampling variation and the small test set limit the claim. This spec scores a deterministic strategy proxy; a real 8-ball simulator or game outcomes are needed to measure actual playing skill.

## Physics-backed experiment

This is a separate spec and run; it does not reuse the earlier four-choice grader.

- [120-task physics spec](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_292fba182bc442de9caa9e65971d3c2e): 96 train, 24 held out.
- [One-task managed diagnostic](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_480e9d6b8a7044bf9e2af90ab373affa/trajectories): completed `ENV_DONE`, reward 0.042647.
- [Held-out baseline](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_219d74926d764a79a81225b7dfeeeef6/trajectories): completed, mean reward 0.2198435; 24 scored, 0 failed.
- [20-step Qwen 3.5 4B training](https://platform.trajectory.ai/sf-hackathon/models/trn_64768d32150747118ea3a8c12b5938b2): submitted to Trajectory; outcome pending at submission. Four task groups per step, four trajectories per group, validation every five steps.

The cloud run is detached from the laptop. After it succeeds, use `uv run python physics_run.py checkpoint-eval` to evaluate its latest checkpoint against the same 24 held-out tasks.
