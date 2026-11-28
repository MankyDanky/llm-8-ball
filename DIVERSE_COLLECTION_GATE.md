# Trajectory data path for a broader 8-ball policy

This is a staged, **read-only** gate. It has not uploaded a spec, submitted an
evaluation, trained a checkpoint, or created a dataset. The playable step-49
Qwen checkpoint remains the source policy.

## What Trajectory can train from

The installed SDK is `trajectory-sdk==0.11.3`. `Client.datasets.add_trajectories`
imports completed **model responses** from a succeeded/cancelled training run
into the SFT train split, or from a completed evaluation into heldout. The
available filters are `reward_threshold`, `no_errors`, and `best_per_task`.
`Client.sft.train` accepts a finalized dataset ID. There is no supported
JSONL, arbitrary trajectory-ID, or scripted search-shot upload in this SDK.
`Client.trajectories.log_event` is telemetry, not a captured trainable model
response. A search policy can choose private practice states, judge a model
shot, and act as a fixed opponent; it cannot silently replace the model's
training output with its own action.

The first v4 SFT source contained 11,726 threshold-selected called-pot shots,
but its audited positive samples had no safety or side spin. Its step-11 SFT
checkpoint tied step 49 on the 1,200-shot screen. A longer pass over that same
source is not evidence-based. The staged `diverse_collection_v1` instead has
36 train and 12 heldout states across varied breaks, defensively useful
positions, and side-spin position plays. Private local witnesses prove each
rare position admits a useful shot; those witnesses are absent from the
model-visible runtime. The `diverse_collection_v2` dense reward prototype
produced physically different scores for safety and side-spin counterfactuals,
but its [full-game alignment audit](diverse_collection_v2/game_alignment_search24_report.json)
disagreed with the stronger search24 winner in **9 of 16** pairs whose winners
differed. It is not approved as a paid training reward. The v1 collector is
also a tactical **diagnostic**, not a validated game-winning reward.

## Next paid experiment, after the current prompt comparison settles

Start with a small **evaluation-only** screen of 18 train states and three
heldout states, one scenario per three-task cycle, sampled four times per task
at temperature about 1.0: 84 one-shot model responses. This tests whether
the live model ever chooses effective safeties or useful side spin on those
states. It does not itself create an SFT train source. Before spending, run
one managed task diagnostic per scenario and inspect native reward and ending.
The evaluation should use the step-49 checkpoint, the playable league-v4
observation, and the unchanged full-v3 JSON shot controls. Its actor response
must be replayed by guarded `Game.play`, with no private witness or teacher
action in the prompt.

The read-only reporter is:

```sh
uv run python diverse_collection_gate.py plan
uv run python diverse_collection_gate.py audit-source \
  --bench-id bm_... --run-id evr_... --kind eval --split train \
  --output diverse_train_screen_report.json
uv run python diverse_collection_gate.py audit-source \
  --bench-id bm_... --run-id evr_... --kind eval --split test \
  --output diverse_eval_native_report.json
```

This reporter verifies the exact uploaded task names, split, build readiness,
source checkpoint, model, three-message prompt, native reward explanation,
and independently replayed guarded outcome for every `ENV_DONE` trajectory.
Its predeclared train-source screen requires at least eight native samples
per scenario; effective safety and spin results on at least two distinct
states each; material *within-state* reward variation on at least two states
per rare scenario; and at least 75% desired rare-skill outcomes among samples
that would pass the SFT reward threshold. An evaluation report can show the
same counts but cannot by itself pass the train-source screen.

If this screen shows no model-generated rare-skill examples, stop before any
long RL or SFT run. Improve the shared **inference-time** observation/prompt
or policy exploration while retaining all numeric controls, then repeat a
small screen. Do not expose the private witness as a supposed training label
unless the same assistance will exist at inference.

If rare skill yield and within-state variation are real, first validate the
reward against paired full-game continuations, particularly with search24.
A reward that regularly prefers a losing shot cannot justify a long run.
Only after that alignment test passes should a bounded one-shot RL collection
pilot monitor actual attempted/graded counts and optimizer steps. Cancel if
attempts exceed the prepriced allowance without updates. For a larger SFT
source, create separate break, safety, and position
collection runs so the SDK's per-run threshold filter can control their mix.
Import each source with `reward_threshold=.78`; the importer cannot filter by
scenario, intent, or arbitrary ID. Audit **every** imported member before
finalization:

```sh
uv run python diverse_collection_gate.py audit-source \
  --bench-id bm_... --run-id trn_... --kind training --split train \
  --output diverse_train_native_report.json
uv run python diverse_collection_gate.py audit-dataset \
  --dataset-id dset_... \
  --source-report diverse_train_native_report.json \
  --source-report diverse_eval_native_report.json \
  --output diverse_dataset_audit.json
```

The dataset gate requires exact equality to all eligible native trajectory
IDs, matching split/source/reward, disjoint train and heldout state hashes,
all three scenarios present, a minimum-to-maximum train scenario count ratio
of at least 1:2, and at least 75% true safety/spin skill among each rare
scenario's train members. Legal wins do not count as proof of safety or spin.
Balanced membership alone does not approve SFT: a game-aligned reward and a
successful small SFT pilot are still required before a longer weight run.
A candidate then needs fresh paired full-game tests
in both seats and opening cohorts before any playable-model switch.

## Credit gate

At the read-only billing snapshot used here, **$489.5671** was posted across
267 run bills against the user's stated $1,000 initial credits. The cancelled
batch-four SFT run had no posted bill, so the existing guard held $75 for it;
the batch-one fallback had posted $5.9072 of a $20 allowance, leaving $14.0928
held. The prompt A/B reserved $60, and the standing reserve was $325 ($75
unsettled, $100 future evaluation, $150 retained margin). This leaves about
**$36.34 arithmetic headroom** before a new collection allowance. There is no
verified wallet balance or provider-side dollar stop. Re-read posted charges
and active runs after the prompt A/B finishes; do not consume the remaining
headroom on a collector without preserving enough for an independent game
evaluation. Price a pilot from its diagnostic's actual bill rather than the
old one-shot run's step rate.
