# Game-outcome-dominant training reward candidate

The original spec was [uploaded to the sf-hackathon Trajectory project](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_cd84f14bf5934c9ab24e756c7d5a8397) and six managed diagnostics passed native replay. An audit then found that a first-shot foul could still earn 0.9 when the fixed continuation bot later lost. **That uploaded spec is superseded and must not be used for training.** The foul-guard revision is [uploaded and ready as `bm_75772203c6ac4ce6bc061f014f3c6198`](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_75772203c6ac4ce6bc061f014f3c6198), with packaged source digest `2c85e2dba803acb75d4994af7884c472652378f89195eb92f7bcf511dedc3c9f`. Six fresh managed diagnostics completed with native `ENV_DONE` and exact physical reward replay. The [384-response sample screen](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_c7db2490970e41a4ab915e45f2a0fd66/trajectories) was accepted and is running; no optimizer run or new trained checkpoint exists yet. The model still returns the full playable v3 action: free angle,
power, side/top spin, elevation, cue placement when legal, and pot or safety
calls. `reward.py` replays that action through the same guarded `Game.play`
physics. Clean shots then use a fixed 24-simulation search policy for **both seats** to
the 8-ball winner; first-shot fouls score zero immediately. Solver errors and games that exceed the 40-shot continuation
cap are harness failures, never zero-valued actor shots.

For a clean shot, the score is **0.90 × completed-game win + 0.10 × physical tactical quality**.
The tactical term comes from the v2 guarded successor metric. A legal win
therefore always outranks a legal loss, regardless of the tactical proxy;
invalid actions, immediate 8-ball losses, and first-shot fouls receive zero.
This avoids rewarding a foul when the frozen continuation later fails, and fixes the v1/v2
reward's direct disagreement with a stronger game continuation, while leaving
a small gradient between actions whose continuation winners tie.

The [64-shot physical replay](offline_report.json) checked 32 frozen witness
versus counterfactual pairs against the independently saved search24 outcomes.
The original frozen winners and follow-up shot counts reproduced exactly in
the separate offline audit. Six first-shot foul arms now receive zero, including
four that would have won under the fixed continuation. The revised reward orders
**15/16 different-winner pairs** in the winner's favor; the one exception
is an intentional foul override. Clean first shots rank the winner in 14/14
different-winner pairs. Among 16 same-winner pairs, its mean absolute
reward difference is 0.199491, largely reflecting foul penalties. These selected
actions **do not** show that Qwen samples these
shots, that tactical tie-breaking predicts wins under another continuation,
or that a weight update improves play.
The tactical tie-break's predictive value under other opponents remains unproven.

Before cloud optimization, a native same-prompt sample screen must show
diverse valid actions and material within-state reward spread on fresh,
hash-disjoint states. A small RL pilot then needs its own independent paired
full-game test against the starting checkpoint using the **same observation**
for both. Only a demonstrated weight gain justifies a longer detached run.
The completed cloud v12 prompt comparison used the old step-49 weights and is
separate from this candidate; v12 won 49/100 paired games versus the current
v4 prompt's 50/100, so the browser bot remains on v4.

## Offline Trajectory pilot package

`spec.py`, `harness.py`, `packaging.py`, and `Dockerfile` stage this reward as a
**generative, one-response** Trajectory task. It uses the 36 frozen training
states and 12 separate held-out states from `diverse_collection_v1`, with
their original split and state IDs. Each split cycles through break, safety,
and position scenarios. The only actor input is `SYSTEM_PROMPT` plus
`prompt_v13.observation(game, shot_number)`; the latter adds bounded public-state
physics advice on regular shots while leaving the full v3 action space open.
The runtime contains neither `selection_witnesses.json` nor offline audit
reports. Training and future inference must use this same observation and
guarded physics; the current playable bot has **not** been switched to v13.
The live `play/server.py` now accepts opt-in `--bot-prompt prompt-v13` with
`--shot-spec v3`. A same-state local-model request test checks byte-for-byte
system/user message parity with the training harness.

The harness logs one native `diverse_v3_fullgame_hybrid` reward and the entire
grade summary. A finished valid shot, including a bad shot, is `ENV_DONE`.
Malformed or incomplete JSON is a scored zero. A cut-off model response is
`TRUNCATION` without a grade. Pooltool failures or a game that reaches the
40-shot follow-up cap are `ERROR` without a grade. These distinctions prevent
optimizer updates from treating an ungraded simulation failure as a loss.

Run the local package preview and focused tests without contacting Trajectory:

```sh
uv run python -m diverse_collection_v3.upload preview --train-count 18 --test-count 6 --repeats 8
uv run python -m unittest tests.test_diverse_collection_v3_spec -v
```

The representative local audit passes six train/test × scenario physical
replays through both the live code and the staged runtime, including exact
reward, winner, and follow-up shot count. It also checks same prompt text,
full grade logging, no witness file, and invalid/cut-off/error endings.
The staged spec can represent 24 distinct states × eight independent model
samples with `--train-count 18 --test-count 6 --repeats 8`. Trajectory's
`val_trajectories_per_task=8` evaluation option is another way to sample each
state repeatedly; do **not** combine it with eight repeat-indexed tasks unless
64 samples per state are intended. Evaluation defaults to test-only, so use
`task_split="all"` for this mixed train/test signal screen. Use a nonzero
sampling temperature, such as 1.0, so repeated samples can differ.

The corrected spec is ready on Trajectory and its six fresh diagnostic
trajectories passed strict prompt, action, and physical reward replay. These
single-shot diagnostics verify wiring; they do not establish useful safety or
spin behavior, full-game improvement, or a new model. The user
reported **542.04 credits remaining** in the `sf-hackathon` wallet on
2026-11-26. SDK posted run charges are a separate ledger; do not subtract them
from that wallet figure. Before a paid pilot, account for pending charges and
measure the price of one managed
diagnostic in each scenario and split. The current
wallet plan separately holds up to 60 for the active prompt run, 89.0928 for
unsettled SFT, 100 for independent evaluation, and 150 as retained margin;
the resulting uncommitted envelope is 142.9472 credits. If a fresh wallet
balance or the native cost upper bound does not fit that envelope, hold the
pilot. Inspect six diagnostic trajectories for `ENV_DONE`,
native reward components, correct public prompt, and full v3 JSON validity.
For a repeat-sample screen, require no ungraded physics or continuation
failures, at least 95% schema-valid shots, within-state reward spread ≥0.02 in
at least three states per scenario, different terminal winners in at least
three states per scenario, and observed physically effective clean defense and retained called pots
with spin. A missed pot call that leaves the opponent a harder table counts as
defense because it has the same physical turnover as a declared no-call safety;
the report separately counts explicit safety declarations. A pilot optimizer then needs an independent paired full-game win
test against the starting checkpoint with identical prompts on both sides.
These are predeclared signal gates, not claims that the present model passes.

```sh
uv run python -m diverse_collection_v3.offline_audit
```

## Exact wallet and native pilot gate

The [local pilot launcher](../diverse_collection_v3_pilot.py) uses the full
36-train/12-test-state spec with **one task per state**, and an evaluation of
eight model samples per task (384 responses total). Its diagnostics use base
Qwen to check runtime wiring; the sample screen pins the playable step-49
checkpoint. The script reserves 9 credits for revised diagnostics, 3 for the
revised spec build, 2 for the finite sample screen, and 70 for a three-step pilot, in addition
to 399.0928 credits of prompt, SFT, independent evaluation, and margin holds
and a separate 12-credit hold for the superseded spec and diagnostics. At the
reported 542.04 wallet balance, 46.9472 credits remain after all holds. The
revised diagnostics, upload, and this capped 384-response sample screen may
use that user-reported anchor; pilot submission requires a fresh provider
wallet quote checked within 15 minutes. The posted SDK ledger is not subtracted from that wallet.
If a held bill later settles, retaining its full hold may conservatively
count it twice and block new work.

The exact sample gate requires all 384 native `ENV_DONE` grades, 95% valid
full-v3 actions, material hybrid-reward variation and **different terminal
winners among clean first shots** in at least nine of 36 training states and at least three per
break/safety/position scenario, plus effective clean
defensive leaves and useful side-spin retained pots in at least two train states and
one held-out test state each. It cross-checks every evaluation reward and the
run mean against independent physical replay. The report also counts first-shot fouls.
The [sample screen `evr_c7db2490970e41a4ab915e45f2a0fd66`](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_c7db2490970e41a4ab915e45f2a0fd66/trajectories) completed with **384/384 native `ENV_DONE` grades and zero failures**. Its [strict report](../diverse_v3_foulguard_native_sample_report.json) checked every provider reward and the run mean against the exact guarded physical replay. The predeclared signal gate **failed**: 380/384 actions were schema-valid, but only 6/36 training states had both material clean-shot reward variation and different terminal winners, versus the required nine. The model chose the identical break action in all 128 break responses; two break states fouled in every reply. Effective clean defensive leaves appeared in nine train and three test states, while useful side spin appeared in only one train and no test states. No v3 pilot optimizer was submitted.

The original approved sample projection was 1.0589158816 credits at the fallback 4× diagnostic price. Six corrected diagnostic bills later posted and yielded a 0.5650825152-credit 2× projection. The billing endpoint subsequently listed **0.1276165894 credits** for the completed sample evaluation; later adjustments may still post.
When their evaluation bills have posted, its projected price uses those six
bills with a 2× allowance. While the corrected bills are pending, a
sample-only fallback uses the six posted bills for the superseded spec's same
prompt and state mix, conservatively taking a larger posted corrected bill
where available, with a **4× allowance**. That older ledger is a price
proxy, never reward or skill evidence. Either estimate must fit the 2-credit
sample cap. The
wallet balance is checked separately for affordability, never used as a
per-shot price, because unrelated runs and the spec build can move it.
The pilot needs the completed native sample report, all six corrected
diagnostic bills, a fresh provider wallet quote, a fresh independent replay,
and a posted sample bill for its measured cost projection. The older-bill
fallback and user-reported wallet anchor cannot authorize the pilot. No Trajectory option
provides a hard dollar or rollout stop; the `watchdog --cancel-on-limit`
command can request cancellation after a visible overrun, with billing lag.

```sh
uv run python diverse_collection_v3_pilot.py plan
uv run python -m unittest tests.test_diverse_collection_v3_pilot -v
```

The corrected spec and six diagnostics are complete. The fixed-size sample
screen used the user's reported wallet anchor while its 2-credit cap and other
holds remained in force. Reproduce the completed native report with:

```sh
uv run python diverse_collection_v3_pilot.py samples-report
```

`--wallet-anchor` uses the user's 2026-11-26 report without pretending it
was checked again. The separate 12-credit old-work hold and 150-credit margin
remain reserved. The failed signal gate blocks this v3 pilot even if its bill
posts and the wallet is sufficient. The [local v4 post-break candidate](../diverse_collection_v4/README.md)
uses a revised public-state prompt with the same corrected physical reward and
full shot controls; it needs a separate native signal screen before training.
