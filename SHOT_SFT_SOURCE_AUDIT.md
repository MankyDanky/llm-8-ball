# Historical one-shot SFT source audit

Reproduce the native Trajectory and local geometry checks with
`.venv/bin/python shot_sft_source_audit.py`. Its machine-readable result is
[`shot_sft_source_audit.json`](shot_sft_source_audit.json). The script creates no
cloud resources.

## Candidate source

The v4 Qwen3.6-35B-A3B shot run
[`trn_189a30e22e514d4585641b085ca1e786`](https://platform.trajectory.ai/sf-hackathon/models/trn_189a30e22e514d4585641b085ca1e786)
was cancelled after 204 optimizer steps. Its immutable spec is
`bm_c3a3af873c7342249af5543f97fc0d77`. Native training metadata lists
20,952 `ENV_DONE` trajectories and 24 cancelled attempts. A Trajectory dataset
`reward_threshold` filter with value `0.78` would admit **11,737** completed
single-shot examples from **3,169 distinct training tasks and physical table
geometries**. All selected shots are regular-phase: 11,465 reward-0.78 called
pots, 25 reward-0.82 multi-pots, and 247 reward-1.0 legal 8-ball wins. The v3
scorer assigns a foul or malformed shot zero, so these reward values exclude
both; native explanation samples verified the same. No break-shot examples
enter at this threshold.

The selected state coverage is 955 open, 856 solids, and 841 stripes positions
without cue placement, plus 172 open, 173 solids, and 172 stripes positions
with ball in hand. Its 3,169 geometries have **zero** overlap with the 300 v4
test states (273 distinct geometries), 1,200 v9 test states, or 40 league-v4
test openings. A deterministic 120-example source sample replayed under the
current guarded v8 Pooltool engine with **120/120 clean successes**, exact
native reward agreement, and no errors. This is a sample check, not an
exhaustive replay of all 11,737 trajectories.

The historical v4 system prompt and complete shot schema match the current
game. The sampled historical user prompt differs in one line: it mentions
`jump/masse`; the current prompt states that this simulator cannot produce
airborne jumps. The full-game league also prepends turn and group counts to
the same shot prompt. These are prompt-distribution differences for an SFT
pilot to test in independent full games.

The Trajectory dataset API accepts **one** filter per add: `reward_threshold`
or `best_per_task`. `best_per_task` would yield approximately **5,239** v4
training examples, but 2,070 of those task IDs never had a reward-0.78 shot.
It cannot simultaneously deduplicate by task and guarantee clean called pots.
For a success-only pilot, use `reward_threshold` 0.78 and check that the
finalized dataset contains clean native members. The actual Trajectory import
added **11,726** members; a separate
[`dataset import audit`](shot_sft_dataset_import_audit.json) identifies the 11
clean, reward-0.78, final-step trajectories absent from its source-attempt set.
All 11 came from three trailing policy-step-204 task groups of the cancelled
run. The operation reported zero skipped examples and no source errors, so
the exact backend exclusion rule is unverified. The dataset's native 11,726
members are the authoritative training count.

The proposed held-out source is the step-49 v9 evaluation
[`evr_510b48b98d3b45b98d959d870c7dd51a`](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_510b48b98d3b45b98d959d870c7dd51a/trajectories).
It is a completed 1,200/1,200 `ENV_DONE` test split from exact playable
checkpoint `cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0`. At the same 0.78
filter it contributes **621** held-out examples, with no source/held-out
physical geometry overlap. Held-out SFT loss on selected successful shots is
only an optimization check; fresh complete games determine whether skill
actually improves.

## Guarded v9 comparison and action breadth

The guarded v9 RL run
[`trn_06825c74102d42ea93bdbc4797f2df90`](https://platform.trajectory.ai/sf-hackathon/models/trn_06825c74102d42ea93bdbc4797f2df90)
started from exact playable step-49 weights and uses the current no-jump
prompt. Its 3,088/3,088 native trajectories completed. At reward 0.78 it
offers 1,846 successful shots from only **470** distinct task states. Of
these, 113 physical geometries are already in v4's selected set; the v9
training file copied every v4 regular training geometry as legacy states, so
the two source pools are not independent. V9 alone does not meet the
1,000-state breadth target.

Neither success-only pool covers the full behavioral range needed for a
strong game policy. In a deterministic 120-shot v4 sample, all were called
pots; none were safeties or used side spin, 13 used nonzero top spin, four used
nonzero elevation, and the sampled power ranged from 0.005 to 0.375. A
matching v9 sample had 120 called pots, zero safeties or side spin, 120
nonzero top spin, zero elevation, and power from 0.016 to 0.22. Both samples
covered all 15 called ball IDs and all six pockets. The parser still gives
the model every human shot control; the selected demonstrations do not teach
effective use of many of them.

**Decision:** a small SFT pilot from the step-49 checkpoint on v4's
success-filtered shots is justified as an experiment, provided it has a
strict independent full-game promotion gate. A long SFT run on these pools
alone is not justified. The larger training plan needs successful examples
of defense, banks, kicks, meaningful spin, and positioning or directly
measured game outcomes.
