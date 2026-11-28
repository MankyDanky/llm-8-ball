# Relative aim gate: step 49 checkpoint

The same Qwen checkpoint played 80 matched held-out 8-ball games in each variant: 40 openings with both actor seats. Both variants used the same guarded v8 runtime, frozen opponent, inference settings, and physical game rules. Trajectory completed and scored all 160 games with no failed or cancelled rollouts. The local native audit verified the task identities, opening hashes, ENV_DONE terminations, reward components, and run metadata.

| Variant | Trajectory run | Wins | Losses | Match score | Actor fouls | Relative-aim shots |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Exact v8 control | [evr_540daa978678495baa3145f386798c1b](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_540daa978678495baa3145f386798c1b/trajectories) | 40 | 40 | 0.5000 | 95 | 0 |
| Optional relative aim | [evr_58fed4818b264eab99fb22f8e19ce3a2](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_58fed4818b264eab99fb22f8e19ce3a2/trajectories) | 41 | 39 | 0.5125 | 89 | **0 of 829 actor shots** |

The paired match-score difference was **+0.0125** for optional relative aim, with a 95% rack-bootstrap interval of **[-0.0875, +0.1125]**. Across matched games, the candidate did better in 14, worse in 13, and tied in 53. This does not establish a performance gain. More importantly, the checkpoint never emitted `aim_offset_deg`, so this evaluation measures only the effect of additional prompt wording, not the utility of the new action representation.

**Recommendation:** Keep the existing v8 absolute-angle action format for current training and gameplay. The isolated `state_action_v9` parser remains available for a later controlled test if the model is explicitly taught to use relative aim. Do not promote this prompt on the basis of these results.

Reproduce the audit with:

```bash
uv run python relative_aim_gate_report.py \
  evr_540daa978678495baa3145f386798c1b \
  evr_58fed4818b264eab99fb22f8e19ce3a2
```

The full audited JSON is in [`relative_aim_gate_result.json`](../relative_aim_gate_result.json).
