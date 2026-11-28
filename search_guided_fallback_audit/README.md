# Search-continuation reward counterfactual

This is a **read-only rejection test** for a possible training reward. It uses
the previously completed [temperature-1.0 decision-v11 calibration](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_0527dabadbf44c0c871afdc8d0e27c87/trajectories),
which recorded 120 native `ENV_DONE` grades from 15 fixed states, eight model
samples per state. The actor saw the playable league-v4 observation and
returned unrestricted v3 shot JSON. No new Trajectory resource is created.

The audit retrieves the source trajectories and checks their native grades,
one-turn transcripts, state identities, and source first-shot events. It
replays each distinct valid model shot through the guarded playable physics in
a temporary copy of the pinned v11/v12 runtime. Two deterministic private
policies, search8 and search24, finish both seats separately. The hypothetical
reward is their mean game outcome, with an optional 80% outcome / 20% v9
successor-quality score. Neither policy supplies an action to the actor.

Run the audit and its focused offline tests:

```sh
uv run python -m search_guided_fallback_audit.audit
uv run python -m unittest tests.test_search_guided_fallback_audit -v
```

The checked [report](report.json) records the native run ID and its exact
sample counts, replay parity, per-state reward spans, and within-state
agreement with the separate frozen-step-49 completion winner. Re-running
refuses to replace the report if results differ.

**Result:** all 120 source shots were valid, but they contained only 33 distinct
state/action pairs. The existing frozen-step-49 outcome varied materially in
4/15 states. Search8 varied in 4/15, search24 in 5/15, their average in 5/15,
and the 80/20 combined reward in 5/15. The average agreed with the source
winner ordering in only 43.9% of 57 repeated-sample, within-state comparisons
when ties count as half. It misses the provisional 8/15 signal screen. This
reward is **not suitable for a paid pilot on these sampled actions**.

These are exploratory states and sampled actions, so the negative result does
not prove every state or reward design is flat. The pairwise comparison uses
repeated model samples and is descriptive, not an independent estimate of
future win rate. No model was trained or deployed by this audit.
