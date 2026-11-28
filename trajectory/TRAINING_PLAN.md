# Training plan and decision gates

The target is **full-game win rate in the playable simulator**, using a Qwen policy
that chooses the same physical shot and calls available to the human player. The
one-shot reward is a curriculum signal; it is not the final measure of skill.

## Latest decision (2026-11-26)

The bot the user played in the browser is the deployed **step-49** checkpoint.
No newer weight-training run is active or promoted. The completed 200-game
`prompt_gate_v12` evaluation compared two observations for those **same
weights**: v12 won 49/100 paired games versus 50/100 for the current v4
prompt. It did not improve the checkpoint or justify a browser prompt change.

The user checked the Trajectory `sf-hackathon` wallet on 2026-11-26 and
reported **542.04 credits remaining**. This is the current budget source;
SDK posted-run charges are a separate ledger and do not reconcile with the
wallet yet. Six managed v3 diagnostics and the v3 spec upload have completed;
the 384-response signal screen and any new paid training remain unsubmitted.
Any new stage must use a wallet-based cap that
reserves enough for independent evaluation and a retained margin.

Conservative planning envelope from that wallet snapshot: hold up to **60**
for the already running prompt comparison, **89.0928** for the two unsettled
SFT allowances, **100** for independent checkpoint/game evaluations, and
**150** as retained margin. This leaves **142.9472 credits** for a v3 native
signal screen, a short optimizer pilot, and any continuation. The prior
100-step self-play run billed $92.40, but a flat-reward one-shot pilot had a
much higher observed trajectory rate. Neither historical figure predicts the
new v3 cost well enough to preapprove a long run. Measure actual native sample
yield and pilot attempts/charges before setting its step count. Trajectory has
no automatic dollar or total-rollout stop, so a finite-step pilot and a
watchdog are required; the allowance remains a planning limit, not a
provider-enforced cap.

For the foul-guard revision, reserve 12 credits for the superseded diagnostics
and spec, plus 9 revised diagnostics, 3 revised upload, 10 for the 384-response
screen, and 70 for a three-step pilot. These fit within the 142.9472-credit
envelope with **38.9472 credits of additional slack**, beyond the separate
150-credit retained margin. The old six diagnostic evaluation bills eventually
posted at a combined 0.0039766 credits; their scenario-weighted 384-response
projection with a 2× factor was 0.52946 credits. That pricing is preliminary
for the revised spec and does not substitute for the revised six bills. The
user-reported wallet anchor is accepted only for revised diagnostics/upload;
the sample and optimizer pilot still require a current wallet balance.

The locally staged `diverse_collection_v2` dense safety/position reward passed
physical replay tests but failed a stronger full-game alignment check: across
16 frozen shot pairs whose winners differed under a 24-simulation continuation,
its reward preferred the eventual winner in seven and the loser in nine.
Therefore it is not approved for paid optimization. The sparse v1 skill reward
had the same 7-versus-9 alignment on these pairs. A new
[`diverse_collection_v3`](diverse_collection_v3/README.md) hybrid spec
mixes 90% guarded game outcome under a fixed search24 continuation with 10%
physical tactical score. The original version
replayed 64 actions to completion and ranked all 16 different-winner pairs
correctly under its fixed continuation, but its same-winner tactical guidance is unverified on model
samples. The [v3 cloud spec](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_cd84f14bf5934c9ab24e756c7d5a8397)
and six managed diagnostics exist, but that uploaded reward is superseded:
an offline audit found four first-shot fouls that would have received 0.9
because the fixed continuation later let the shooter win. The staged
foul-guard revision scores a first-shot foul zero after its physical shot,
and 64 offline replays now rank the winner in 15/16 different-winner pairs
(14/14 for clean first shots). This revision has no cloud spec or new trained checkpoint.
The read-only
[`diverse_collection_gate.py`](diverse_collection_gate.py) now specifies a
native model-shot and exact SFT membership screen for the v1 collector. That
collector is a diagnostic until it proves Qwen actually generates useful
safeties and side-spin positions with within-state reward variation. A longer
run on the old mostly ordinary-pot SFT source or this unaligned dense reward
would not be evidence-based. The next experiment remains contingent on a
fresh wallet check, posted diagnostic bills, and a small native skill-yield
screen, while preserving all v3 player shot controls.

The playable step-49 Qwen3.6-35B-A3B won **76/100** varied-break full games
against Claude Sonnet 5.5 and **76/100** against GPT-6.1 Sol on the same
Trajectory simulator, with both starting seats and zero rollout failures. The
full [native results](RUNS.md#varied-break-full-game-comparison-of-the-playable-bot)
use the current v3 physical shot controls and league-v4 observation. This
establishes a sizable head-to-head lead under those inference settings, but
does not establish GamePigeon physics parity or human-player strength.

The [batch-one SFT fallback](https://platform.trajectory.ai/sf-hackathon/models/trn_12007545981f4e06986ac2aa41e1772f)
failed internally after 11 of 20 optimizer updates. Its last deployable
checkpoint received a [frozen 1,200-shot native comparison](sft_step11_shot_gate_report.json)
against playable step 49: mean reward **0.504350 versus 0.504339**, a paired
difference of **+0.000012** with a 95% rack-bootstrap interval of
**−0.005893 to +0.005571**. Called pots were 494 versus 497, fouls 120 versus
117, and invalid actions 8 versus 9. This does not establish a shot-skill
gain. Stop evaluation of this checkpoint: no league, final-game, or direct
Claude/GPT comparison is planned. Step 49 remains the playable bot.

An earlier 100-step game-level self-play continuation did not establish
an improvement. Its step-75 candidate won 111/200 versus 100/200 for step 49
on one sealed cohort, but a larger independent 400-rack, 800-game-per-model
[replication](replication_gate_v12_report.json) found 401/800 versus 400/800,
with a paired 95% interval of −3.125 to +3.375 percentage points. The
predeclared promotion gate failed. Keep step 49 in the playable app.

The [private search24 full-game calibration](search_guided_v1_calibration_report.json)
then completed 120/120 native games with zero failures and strict prompt,
action, search-policy, physics, and winner replay. Step49 won 56/120 games,
but only **6/15** repeated starting states had both outcomes across distinct
valid first shots, below the predeclared **8/15** signal gate. The staged
five-step search24 pilot must not be submitted on this state mix. An
independent [one-shot search8/search24 counterfactual audit](search_guided_fallback_audit/report.json)
also found only **5/15** states with material reward variation, so that
fallback should not be trained either. A fresh hard-state curriculum needs
its own calibration before any new paid training pilot. The playable bot
remains step 49.

An [offline physics-plus-search shot-value audit](shot_value_audit/report.json)
replayed the 120 games and scored 31 distinct valid first actions. Its proposed
reward separated actions by at least 0.05 in only **2/15** states and agreed
with observed full-game action ordering in 2 of 10 non-identical comparisons
(five disagreements, three ties). This proxy is not suitable for RL. The
[fresh hard-state calibration](search_guided_hard_v1/README.md) is staged and
tested locally but unsubmitted; selecting new states by scenario alone does
not establish a better reward signal. A read-only native audit of six prior
compatible full-game RL runs found 2,719 winning trajectories but only **405
distinct winning rack-and-seat tasks across 319 racks**. Forty wins had no
model step, and winning trajectories can contain fouls. The public SFT dataset
filters cannot select clean individual shots, so success-filtered SFT from
those runs also fails the proposed diversity and quality gate. No new
improved training run was submitted from these designs; do not promote an
unproven checkpoint.

The [decision-v11 frozen-step-49 continuation spec](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_6274194a05544292be89f5674e4821b9) used one trainable full-control shot per rollout, followed by the frozen playable bot on both sides to a game outcome. All 30 managed diagnostics and the four-task checkpoint smoke evaluation passed with native grades. The exact 75-task same-spec step-49 baseline completed with 75/75 native grades and mean reward 0.425067. The [GSPO pilot](https://platform.trajectory.ai/sf-hackathon/models/trn_fbef1751165a44ce9f1b6a61fcdc2031) was stopped at 11/20 steps after step-ten validation fell to 0.421333. Most training groups had no reward variation, so no longer continuation of this reward/sampling setup is justified. The playable checkpoint stays step 49.

At a later billing check, SDK posted run charges totaled **$489.71**. That
figure is not the wallet balance and should not be subtracted from the user's
current 542.04 wallet report. The SDK does not expose a wallet endpoint, and
some pending or external charges may be missing from its run ledger. The
[two-probe preflight](decision_probe_managed_r2_report.json) and [120-task
replication](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_7df0ecd8c7cb442cafe7b19df5149271/trajectories)
established valid action-reward variation. The
[same-protocol baseline](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_9120d2e550c64a2a8959633d6c8e2e4e/trajectories)
completed 75/75 native grades. The
[five-step two-probe pilot](https://platform.trajectory.ai/sf-hackathon/models/trn_315602968da747ada47f4893276da893)
completed, but its checkpoint failed the independent decision gate. The
[strict comparison](decision_probe_v2_checkpoint_report.json) found no gain on
60 untouched states. Its full-game gate was not submitted, and step 49 remains
the playable bot.

A separate [200-game search-opponent gate](search_teacher_gate_v1_report.json) found a fixed 24-simulation physics search won **136/200 (68%)** against the playable step-49 checkpoint on fresh post-break and varied-break racks in both seats, with 200/200 native grades and no failed games. Its paired-rack 95% interval was **61.5–75%**; search won 71/100 post-break and 65/100 varied-break games. This establishes a stronger game opponent on this simulator. It does not demonstrate a better trained model. The installed Trajectory SDK has no direct route to ingest the search policy's shot examples; a search-guided RL collection pilot could capture high-quality model trajectories for later SFT.

## Current evidence

- The v3 action contract accepts any legal aim angle, power, side and top spin,
  elevation, cue placement when permitted, and a called ball/pocket or safety.
  The playable game, training harness, and direct-match harness use the same
  Pooltool simulation and rules. The model's observed tendency to use little
  spin does not remove those controls from its action space.
- The evaluated Qwen3.6-35B-A3B step-25 checkpoint scored 0.480994 on 300
  held-out shots, versus 0.291049 for its base model and 0.376608 for GPT-6.1
  Sol. In paired full games it won 79/100 against Claude Sonnet 5.5 and 67/100
  against GPT-6.1 Sol. The [run record](RUNS.md) links the exact results.
- The 27B run's [step-100 evaluation](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_b5c95e55d86542fbb20b32f24bf1f403/trajectories)
  finished 300/300 with no failures. Its mean on the 272 regular shots was
  0.569863 versus the playable 35B step-49 checkpoint's 0.550743. The paired
  gain is +0.019120 with a 95% interval of −0.003511 to +0.041653, so model
  selection is still inconclusive. Its [balanced 80-game
  comparison](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_55d8f9dbadad41ea8bfc0069764a5f75/trajectories)
  finished cleanly with 37 wins against the frozen 35B step-49 bot, versus
  40 wins for the 35B baseline on the same openings. The paired difference is
  −3.75 points (95% interval −15 to +7.5), so 27B has no demonstrated
  full-game advantage and does not justify its higher output-token price.
- The v3 35B pilot's [step-49 evaluation](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_2960b0dd98584ca6acd22657da84e59e/trajectories)
  finished 300/300 with mean 0.592673, 181 legal called pots, and 22 fouls.
  This is +0.111679 over its step-25 checkpoint on the same states (paired
  95% interval [+0.077275, +0.148973]). It is the strongest fully evaluated
  shot checkpoint so far. However, it pocketed the 8 on all 28 fixed-rack
  break tests, while step 25 did so on none. On the 272 regular positions,
  its mean reward improved from 0.510214 to 0.550743. The fixed-rack breaks
  account for about 67% of the aggregate +0.111679 gain. The original 100-game
  match results are dominated by that repeatable break outcome; paired
  post-break matches are the better game-level decision gate.
- The [paired post-break benchmark](RUNS.md#post-break-full-game-comparison-of-the-step-49-bot)
  starts from 50 distinct legal break outcomes and swaps the first player on
  each table. Step-49 Qwen won 80/100 against Claude Sonnet 5.5 and 71/100
  against GPT-6.1 Sol, with no one-shot wins or failed rollouts. These are
  encouraging full-game results in this simulator, but a new checkpoint must
  beat this same gate before replacing the playable bot.
- The [v4 35B shot stage](https://platform.trajectory.ai/sf-hackathon/models/trn_189a30e22e514d4585641b085ca1e786)
  started from the verified step-25 weights and expanded training coverage to
  12,000 reachable positions. It was cancelled at 204/5,000 steps after the
  step-200 gate; its committed checkpoints remain available.
  Its step-100 checkpoint scored 0.559383 on the 272 regular test shots versus
  step 49's 0.550743 (paired interval −0.019347 to +0.035841). In 80 held-out
  full games against frozen step 49 it won 41, versus 40 for step 49 on the
  same paired openings. Both differences are inconclusive. The 1,170 training breaks and 28
  held-out breaks still share fixed rack geometry.
  The separate v3 35B run was cancelled at 110/150 after its step-100
  checkpoint fell to 0.500252 on regular shots, significantly below step 49's
  0.550743 (paired old-minus-new interval +0.018153 to +0.083218).
- The v4 [step-150 checkpoint](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_30fc1cd1b2d44840bfe8ce28347f10a8/trajectories)
  improved regular-shot mean reward to **0.579377** versus step 49's **0.550743**
  (paired 40-rack interval **+0.005095 to +0.053923**). Its [80-game
  league result](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_6d7d39f7eb28458ea366ce05ef0c6434/trajectories)
  was **44 wins** versus the step-49 baseline's **40** on the same openings;
  the +5-point difference remains inconclusive. At the step-200 gate,
  [300 held-out shots](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_e908db2b24a44fd19eadfe96197ad005/trajectories)
  had regular-shot mean 0.579475, effectively equal to step 150's 0.579377
  (40-rack paired interval −0.019821 to +0.020857). Its [80-game league
  evaluation](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_c58137f5b4bc483ba81ef45b947051d5/trajectories)
  won 39/80, versus 44/80 at step 150 and 40/80 at step 49. With no credible
  game-level gain, the shot-only run stopped at step 204 to reserve credits for
  full-game training. The playable bot remains step 49.

## State and action representation

The prompt states the phase, assigned group, legal first contacts, ball-in-hand
mode, exact ball coordinates, pocket coordinates, table size, and the mapping
from angle, power, spin, and elevation to the physical shot. The action is one
strict JSON object; unknown or missing controls do not silently default. The
v3/v4 prompt adds at most 12 advisory direct-pot suggestions. An audit found
that 1,396 of 3,144 held-out regular-state suggestions had a cut angle over
90°, and many ball-in-hand hints relied on an unstated cue position. The
[separate v5 spec](physics_v5/README.md) filters impossible direct cuts, gives
each ball-in-hand hint a legal cue position, and caps hints at six. It keeps
every shot control, the same 12,300 states, and the same reward. The
[300-state same-checkpoint comparison](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_af701f09930e4bcd867d4114f679125c/trajectories)
completed with native grades and zero failures. On 272 regular shots, v5
scored 0.552286 versus v3's 0.550743 (paired 95% interval −0.016295 to
+0.019513); both made 181 legal called pots. This supports prompt viability,
not a skill gain. Any training switch requires its own pilot and full-game
gate.
The full-game v5 prompt gate used the exact step-49 weights and 40 paired
openings in both seats. It won [33/80](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_067c9e1174034749a3d5adc8722b84a3/trajectories)
versus [40/80 with the current prompt](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_167ead5513f8434bb8e4e81fbb09a536/trajectories),
with 128 versus 95 physical fouls and two versus zero invalid calls. The
paired interval for the −8.75-point difference includes zero, but this is
enough evidence to keep v5 out of the playable game. Its shot-only 25-step
pilot was cancelled before any optimizer update to conserve credits.

The immutable [revised v5 league spec `bm_a0233a4c21c84f0b8e931fffd7a2aab6`](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_a0233a4c21c84f0b8e931fffd7a2aab6) then omitted blocked direct-pot hints while preserving full controls and explicit ball-in-hand cue positions; both seat diagnostics passed. The same step-49 checkpoint `cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0` against opponent deployment `dpy_03a842c9aa154fc48ab6e6334adb1896` won only [16/80](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_666dfdadcd6345888f0ca119e43a097b/trajectories), compared with 33/80 on original v5 spec `bm_9309a69ca94d4063a503aa163e330a2d` and 40/80 on v4. Revised-minus-original was −21.25 points (paired 95% interval −31.25 to −11.25). Its 42 invalid shots all called an illegal ball for `intent: "pot"`; 40 followed prompts with zero direct-pot hints. The error is prompt compatibility with frozen weights, not an identified parser bug. The separately uploaded [revised shot spec `bm_0bd5ed8ad94b4a7cadef77ffcad201b3`](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_0bd5ed8ad94b4a7cadef77ffcad201b3) passed its train diagnostic, but its 300-shot A/B and all revised-v5 training were skipped after this gate. Keep the current playable v4 prompt.

## Evaluate the long stage before spending all steps

1. At step 100, require a complete, zero-failure validation round and evaluate
   that exact committed checkpoint on all 300 v4 held-out states. Compare paired
   shot rewards by phase, especially the 272 regular positions, legal called
   pots, fouls, and schema validity against step 25. Treat a gain confined to
   the 28 identical-rack breaks as an overfit result, not proof of better play.
   Inspect spin/elevation use for implausible simulator exploits.
2. Deploy a checkpoint only after its full held-out evaluation passes. Test it
   in the playable game and in balanced post-break full games against the fixed
   GPT opponent. Use 50 distinct opening states in both seat orders, and inspect
   legal 8-ball endings separately from invalid-shot forfeits. Keep the best **evaluated**
   checkpoint, rather than automatically taking the latest step.
3. Repeat the same gates at later milestones, especially if the validation
   reward plateaus or fouls rise. If full-game play stops improving, stop the
   shot curriculum and reserve the remaining credits for game-outcome training.
   A high shot reward alone is insufficient to justify all 5,000 steps.


## Full-game training and self-play

The 2026-11-26 Trajectory RL model catalog lists Qwen 3.5 4B, Qwen 3.6
35B-A3B, Qwen 3.8 27B, and Qwen 3.5 397B-A17B; it does **not** list an
8B Qwen training option. Its quoted input/output token rates are
0.3168/0.9696 for 4B, 0.432/1.2864 for 35B-A3B, 0.672/5.376 for 27B,
and 1.584/7.2 for 397B-A17B. The 397B output rate is about 5.6 times the
35B rate; the 4B rate saves only about one quarter per token. The tested
27B checkpoint did not establish a full-game gain over the playable 35B
checkpoint. Continue the 35B-A3B family for the current budgeted league
stage; reconsider model size only after a same-harness, cost-normalized
pilot shows better full-game outcomes.

The staged `league_v3/` harness plays complete games with alternating seats and
puts 92% of its reward weight on the match outcome. It can use either a physics
search opponent or a frozen deployment of a previous checkpoint. A sequence of
frozen snapshots is practical self-play: the learner gets multi-turn feedback
without both policies changing during the same rollout. It uses the same full
shot schema and game transitions as the playable interface.

The earlier frozen step-25 league spec is superseded by the [post-break league
v4 spec](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_9b55b7a1c6574d5f979d160ecf4c3a35).
The latter has 500 distinct training openings and 40 held-out openings, both
learner seats, and a frozen step-49 opponent. Its 10-step pilot and a genuine
50-step continuation completed. Its [final held-out full-game
evaluation](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_bdcfb3d6ea8943aa9cb319f431b507c8/trajectories)
won 38/80 against the frozen step-49 bot, versus 40/80 for the baseline and
46/80 for the earlier 10-step pilot on the same openings. The final checkpoint
has no demonstrated game-level advantage and is not promoted.

Before launching league training, run both-seat diagnostics, a complete paired
baseline on the selected checkpoint, and a small costed pilot. The launcher can
now select an explicit verified source checkpoint so that a stronger earlier
checkpoint is not displaced by the latest one. Expand to a longer league stage
only if the pilot improves full-game wins and stays within the credit reserve.
Choose a frozen opponent near the learner's measured strength. The uploaded
step-25 opponent is a validated cloud path, but a substantially stronger
step-49 or v4 learner may need a newer frozen snapshot to keep match outcomes
variable across samples. That change requires a newly versioned spec and its
own two-seat diagnostics before training.
Also replace the fixed opening rack in any full-game training spec with varied
legal post-break states or genuinely varied rack geometry. Step 49 learned a
repeatable 8-on-break shot against the fixed geometry, so a league that reuses
that opening could provide little useful multi-turn signal. The isolated
`match_cloud_v4/` evaluation starts from 50 frozen, physically simulated
post-break states and checks both seat orders; use its result before choosing
the league curriculum.
The new `league_v4/` stage implements that correction for training:
500 distinct train and 40 held-out post-break states, each played in both
seat orders, with no exact physical overlap with the 50 match-evaluation
openings or the 12,300 v4 shot states. It keeps full shot controls and uses
game outcome for 92% of the reward. Its [cloud spec](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_9b55b7a1c6574d5f979d160ecf4c3a35)
is ready, both managed seat diagnostics passed, and the two 80-game baselines
completed without failures. Step 49 split 40–40 against its frozen copy, while
step 100 split 41–39 against that same opponent; the paired difference is
inconclusive. The [10-step pilot](https://platform.trajectory.ai/sf-hackathon/models/trn_849bc86951644e9d8990fb42e0528acc)
from step 49 succeeded, with 183/183 native `ENV_DONE` rollouts and 41 used
training groups. It won 46/80 held-out games against the frozen step-49 bot,
versus 40/80 for the baseline on the same paired openings. The +7.5-point gain
has a paired 95% interval of −2.5 to +17.5 points, so it is encouraging but
  inconclusive. An initial 50-step resume attempt was marked successful after
zero optimizer steps, so it must not count as training. A [two-step explicit
state probe](https://platform.trajectory.ai/sf-hackathon/models/trn_8a6dd9b070ac4302ad87f99edf3a87c5)
completed 2/2 genuine optimizer updates and produced new checkpoints. The
[replacement 50-step continuation](https://platform.trajectory.ai/sf-hackathon/models/trn_0780f93c151d4539b120d62654d86cd0)
used the verified flags, started from the pilot's step-10 checkpoint, and
completed 50/50 optimizer steps. Its step-20 checkpoint won 40/80 held-out
games against the fixed step-49 opponent, tying the baseline on those paired
openings; its final checkpoint won 38/80. Do not expand this curriculum until
the opponent mix, reward, or state distribution changes and a new pilot passes
the paired full-game gate. A
frozen checkpoint from the same family is practical self-play without the
instability of two policies updating inside one rollout.
For a 10-step 35B pilot with 80 test games, the local catalog-rate estimate is
about $6.93 under 20 actor shots per game and $85.30 under an 80-shot,
high-token stress case; those figures exclude frozen-opponent inference and
sandbox charges. Measure the real billed rate on the pilot before scaling it.

The shot reward currently gives almost the same score to every legal called pot
and little credit for a defensive safety. It therefore does not directly teach
cue-ball position or defense. Full-game outcome training addresses that gap;
merely increasing shot-curriculum steps may not.

## Credit guardrail

An earlier SDK billing snapshot checked on 2026-11-26 was **$239.09**
across 100 runs after the v4 shot stage was cancelled at 204/5,000 steps;
charges can lag and the SDK does not
expose the actual credit balance.
Against the user's stated $1,000 starting credits, reserve $75 for pending
pilots and evaluations and at least $100 uncommitted. The arithmetic balance
against the user's reported starting credits is $760.91 before any unsettled
charges, leaving at most $660.91 for new work under the $100 margin. The v4
shot stage billed $24.89, and the full-game 50-step continuation billed
$27.63. Four playable-aligned Claude/GPT evaluations completed; the final
league checkpoint test may add charges to this snapshot. Recheck billing before any
longer full-game training stage.
Trajectory has no dollar auto-stop for this run,
so a person or agent must review cost and
quality at the gates above.

The simulator has six pockets and shares rules with the playable interface,
but it has not been calibrated to GamePigeon and does not simulate airborne
jump shots. Results measure this simulator, not the proprietary game.

## Current guarded full-game gate

The v6 mixed-opponent 10-step pilot completed genuine updates but regressed on
the paired 80-game test: step 5 won 35/80 and step 10 won 34/80, versus 40/80
for the incoming playable checkpoint. The step-10 learner made 111 fouls versus
95 for the incoming checkpoint. Neither pilot checkpoint is promoted.

A rare Pooltool cushion assertion seen in a separate prompt evaluation was
reproduced and fixed in the isolated `physics_v8` runtime. Its guard ignores a
reported cushion contact only when the ball is already separating; 20 ordinary
shots remained bitwise identical and the failing shot retained continuous
animation. The immutable v8 full-game spec passed all eight cloud diagnostics.
Its full 80-game incoming-checkpoint baseline finished 40–40 with zero failures,
matching v6 on the same paired openings. The [50-step exploratory cloud stage](https://platform.trajectory.ai/sf-hackathon/models/trn_728232a028e340c4ab36b7cc9795e38d)
succeeded from the proven step-49 checkpoint at learning rate 1e-5. Independent
80-game held-out evaluations of committed checkpoints at steps 10, 25, 40, and
50 won [41](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_dfe266e80ee7446ba5642ab9bac2b425/trajectories),
[43](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_33a1bd39ac8b46fdbee125b9fd8c4f7e/trajectories),
[36](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_031f0e23d2b3499594ae2eeee4f27282/trajectories),
and [41](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_f74efa7862154ad6addbc34c2b064c2c/trajectories)
games, respectively, versus 40 for the same-spec baseline. Every paired
40-opening bootstrap interval includes zero; actor fouls were 85, 112, 87, and
93 versus 95 for the baseline. Step 10 also had one invalid-shot loss. No v8
checkpoint meets the full-game promotion gate; the playable bot remains step 49.

The current step-49 bot's guarded, prompt-matched direct benchmark won
[79/100 versus Claude Sonnet 5.5](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_a2a19ac6edab4430af5ce5bcf7176a64/trajectories)
and [74/100 versus GPT-6.1 Sol](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_ec4130d5661444759483be1297e8e170/trajectories).
The prior unguarded v6 direct benchmark won 88/100 and 73/100, respectively;
those differences do not isolate the guard's effect because the first Claude
responses changed before physics. A future candidate needs clean full-game win
and foul evidence, then direct tests against those same opponents before promotion.

At the 2026-11-26 08:14 UTC posted billing snapshot, 139 run records totaled
**$308.85** against the user's stated $1,000 initial credits. The v8 50-step
training run had posted **$26.27**; the step-50 evaluation had not yet posted.
The arithmetic remainder was **$691.15**, or **$466.15** after a $100 margin,
$75 allowance for unsettled charges, and $50 for future evaluations. The actual
credit-wallet balance is unavailable, billing can lag, and another training
stage requires a fresh bill and quality check.

## Strategic v9 curriculum and fresh final gate

The [v9 shot curriculum](physics_v9/README.md) uses 24,000 reachable training
positions and 1,200 held-out positions from 141 racks. It keeps the complete
v3 shot action and prompt, adds the guarded v8 physics runtime, and rewards
successor position and defensive safety. The full 1,200-shot step-49 baseline
on immutable spec `bm_d49535d145e6476089df3d2bcb9ff03c` completed at mean
native reward 0.504339, with no failures; every reward formula and task
identity passed a strict audit. The 25-step Qwen3.6-35B-A3B shot pilot
`trn_06825c74102d42ea93bdbc4797f2df90` succeeded with 25 recorded
training steps and 3,088 native completed rollout attempts, zero failures.
Its independent 1,200-shot held-out evaluation
`evr_341a1315577e423ebdc2e3eb5c9c4ceb` completed all native grades with
no failures. The strict paired audit found reward **0.506646** versus
**0.504339** for step 49: +0.002308, rack-cluster 95% interval
**[−0.007040,+0.011064]**. Fouls increased from 117 to 130. This does not
establish improvement, so do not promote or scale this shot checkpoint.
Shot reward is a curriculum measure; candidate selection depends on full games.

The [v9 full-game league](league_v9/README.md) keeps the same guarded Pooltool
rules and full shot controls. Training openings are balanced across frozen
step-49, frozen step-150, frozen champion, and physics-search opponents; both
player seats are used. Its reward is 80% game outcome and 20% audited
successor-shot quality. The 80-game test against step 49 uses the familiar
40 paired development openings. The baseline and all opponent/seat diagnostics
finished with native `ENV_DONE` grades before the detached 20-step pilot
`trn_0c57209a216f4a068e92a1c88b4130ac` began. A successful
pilot can be extended in stages of at most 100 steps, with a new bill and
full-game comparison before each stage. A shorter long stage must explicitly
set its learning-rate hold period so decay has time to occur.

The [sealed final gate](final_gate_v10/README.md) has 100 *new* legal
post-break openings, each played in both seats against the frozen step-49
bot. None overlaps the 540 earlier league openings or 50 direct-match
snapshots by seed, state hash, or physical geometry. It is evaluation-only:
choose a candidate on the development games first, then compare exactly
that candidate with the current playable checkpoint on these 200 games.
Require a clean native audit and a positive paired win-rate gain before
promotion, followed by guarded direct Claude/GPT matches. Do not use the
sealed openings for training or repeated checkpoint selection.

The optional relative-angle input was tested on the same 80 development games
and runtime: [control 40/80](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_540daa978678495baa3145f386798c1b/trajectories),
[treatment 41/80](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_58fed4818b264eab99fb22f8e19ce3a2/trajectories).
The model used that field on none of 829 actor shots, so v9 keeps the complete
absolute-angle v3 action it already knows.

The 2026-11-26 09:36 UTC posted billing snapshot listed **$334.19** in 167
runs. The arithmetic remainder from the user-stated $1,000 is **$665.81**;
after $75 for unsettled charges, $50 for evaluation, and a $100 margin,
**$440.81** is available for planned training. The actual wallet balance is
not exposed. The completed 20-step v9 full-game pilot billed **$19.07**;
the 25-step shot pilot's posted amount was still lagging. The [100-step
full-game continuation](https://platform.trajectory.ai/sf-hackathon/models/trn_8926f7ec50144e02932b402d21edb59b)
has a $150 planning allowance, checked against observed charges before any
further stage. These are estimates, not enforced dollar caps.

The 09:56 UTC posted billing snapshot rose to **$338.23 across 173 runs**.
The arithmetic remainder is **$661.77** from the user-stated starting
$1,000, leaving **$436.77** for additional training after the same $75
unsettled-charge allowance, $50 evaluation reserve, and $100 margin. The
100-step long stage was at 7/100 with no reported error; its cost had not
posted yet. Do not start another training stage before its native game
evaluations and a refreshed cost check.

Post-break games alone do not test the playable opening break. The old
browser reset varied ball identities on a single physical rack; this was
associated with repeatable eight-on-break wins in earlier shot tests. A
versioned, held-out varied-rack break-to-eight game benchmark must replay
the actual break in both learner seats, check the opening geometry and native
game endings, and compare any chosen checkpoint with step 49 on paired seeds.
Only after that check should break-to-eight skill be reported. The guarded
post-break Claude/GPT direct matches remain valid evidence for ordinary
midgame play on this simulator.

The first varied-break direct benchmark is now complete for the **current
playable step-49 bot**: it won 76/100 against Claude Sonnet 5.5 and 76/100
against GPT-6.1 Sol on 50 fresh rack geometries in both seats. The paired-rack
95% intervals were 67–84% and 68–83%; just two and one games, respectively,
ended on the break. [The strict report](break_direct_match_v11_report.json)
audited every native game. These opponents used minimal reasoning effort, and
the result measures the shared Pooltool simulator rather than GamePigeon. The
separate **candidate-selection** gate remains unopened: the current long
self-play run's step-25 checkpoint won only 34/80 development games versus
42/80 for its source checkpoint, with 128 versus 104 fouls. Do not promote it.

The [frozen varied-break medium-reasoning sensitivity report](medium_break_study_report.json)
now verifies all 100 native games per opponent on those exact same 50 racks in
both seats, with zero failed rollouts. Changing only the managed opponent's
`reasoning_effort` from `minimal` to `medium` left Qwen ahead: **84–16 versus
Claude** and **75–25 versus GPT**. Relative to minimal reasoning, Claude's
score changed by −8 points (paired-rack 95% interval −20 to +4) and GPT's by
+1 point (−9 to +12). Neither shows a reliable improvement. Claude medium
made 13 invalid shots, mostly illegal cue-ball placements; GPT medium made
none. These are comparisons under the frozen league-v4 prompt, temperature 0,
4,096 output tokens per turn, and disabled Qwen thinking, not a general claim
about either model under other prompts or inference budgets. The playable
step-49 bot remained in place through candidate selection.

The 100-step self-play continuation then completed. Step 75 was the best
development checkpoint at 44/80 wins versus 42/80 for its step-5 source;
step 100 scored 40/80. The single selected step-75 candidate completed the
one-time sealed [v10 paired gate](final_gate_v10_step75_report.json): 111/200
wins against the frozen step-49 bot on new post-break openings, versus
100/200 for the playable baseline. The paired gain was +5.5 points with a
100-opening 95% interval of −1.5 to +13.0 points, so superiority is not
established. Do not promote step 75 or claim the longer training improved
play. The current step-49 bot is the one evaluated against Claude and GPT.
The last posted Trajectory aggregate was $466.97, including $92.40 for the
100-step run; the sealed candidate evaluation had not posted. No additional
training or candidate break-start gate is running.

## Current one-decision pilot and exploration check (2026-11-26)

The [decision-v11 pilot](https://platform.trajectory.ai/sf-hackathon/models/trn_fbef1751165a44ce9f1b6a61fcdc2031)
trained one unrestricted v3 shot from each v4 observation, then froze both
seats to step 49 for the rest of the real guarded game. Its 75-state validation
rewards at steps zero, five, and ten were 0.425067, 0.423733, and 0.421333,
all with zero failed tasks. It was cancelled after 11 completed steps to save
credits. No checkpoint has passed the independent full-game gate; the playable
model remains step 49.

An [action-diversity calibration](decision_v11_calibrate.py) uses one fixed
development state from each of 15 scenarios, eight independent samples per
state, and the same v11 runtime at temperatures 1.0, 1.5, and 2.0. Its
[separate immutable spec](https://platform.trajectory.ai/sf-hackathon/agents/agt_3cba480f6c9941af8108360e76ac4be5/benchmarks/bm_d8ee72c4928c4901b50c62f072fb5687)
was uploaded and all three 120-rollout evaluations finished. At temperature
1.0, all 120 actor responses received native grades and 10/15 states produced
multiple legal shots, yet only 4/15 states had materially different rewards.
Temperature 1.5 also had only four materially varying groups among valid
responses and introduced three invalid actions. At temperature 2.0, 46/120
responses ended in `TRUNCATION` without native game grades, despite the run's
aggregate "completed" status. The strict [reports](RUNS.md) reject that
setting for training. A [counterfactual dense reward](decision_v12/README.md)
replayed every valid actor shot with matching guarded physics and added no
materially varying states. **Do not launch a longer v11 run or even a v12
pilot on this signal.** The next candidate needs a demonstrably more
informative action distribution or curriculum before paying for optimizer
steps.
The [open-table hint coverage variant](prompt_v12/README.md) is staged locally
but requires a same-checkpoint evaluation before it changes any live prompt.

At an earlier billing read, **$480.29** was posted against the user's stated
$1,000 starting credit, leaving an arithmetic $519.71 before delayed charges.
The cancelled 11-step pilot had only $1.63 posted and none of the three
completed calibration evaluations had posted run charges. Their recorded
frozen-model tokens imply approximately $1.89 at catalog rates, but separate
deployment billing is not exposed by the SDK. The pilot's first seven steps used
965 rollouts for 224 nominal (4.31 times nominal) because most same-state
groups had identical rewards. Applying the measured smoke cost with separate
frozen-model tokens and a threefold allowance, **100 additional steps would
project near $388 at this observed rate**, or about $625 if every step matched
the highest observed 231-rollout step. Keep $75 for unsettled charges, $100 for
evaluation, and $150 margin. Do not launch a long continuation from this
reward/sampling setup on the earlier nominal-batch estimate. Reprice after the
remaining charges settle; a redesigned, shorter stage would need its own
cost gate and fresh full-game promotion tests.

## Next falsifiable training design

A two-probe shot workflow was evaluated in a five-step pilot,
not approved for a long run. The same full v3 shot JSON is used for each proposal and the final shot.
Each proposal is simulated on a fresh copy of the same guarded playable game;
the model receives only the immediate physical event and successor table
before choosing its final shot. The real table changes only on that final
shot. At inference the playable bot would need the same loop, so its final
action still maps exactly to the human controls. Any comparison with Claude
or GPT using this extra simulator feedback should give those opponents the
same probe allowance; any human-facing use should expose an equivalent shot
preview or clearly label the bot's assistance.

The source step-49 model completed the planned temperature-1.0 screen on 15
fixed development states with eight independent attempts per state. The
[strict native audit](decision_probe_managed_r8_report.json) found 120/120
graded rollouts, no tool or physics faults, no invalid final shots, and
materially different final rewards across distinct valid actions in 10/15
states, versus four for the one-shot baseline. Final reward exceeded the
first-probe counterfactual by 0.153167 on average; a 15-state cluster
bootstrap gave a descriptive 95% interval of +0.038417 to +0.279750.
Actor moves took 56.959 seconds at the 95th percentile, while complete
rollouts took 174.057 seconds. The screen passes its predeclared preliminary
gate. Reprice a hard-capped five-step 35B pilot from the measured 360 actor
and 2,238 frozen calls, then require a clean 75-state same-spec source
baseline before any optimizer work. The 100-step failed self-play replication
and the flat v11/v12 reward results are reasons to keep that gate strict.
A promoted checkpoint still needs the fresh paired full-game gate with both
seats and opening cohorts, then fair Claude/GPT matches.

The 120-rollout calibration used $1.7043 of estimated deployment tokens at
catalog rates, excluding the posted $0.127491 managed-evaluation charge;
separate deployment billing is not exposed by this SDK. Training would use
only one frozen continuation for the final shot. An earlier smoke-based
projection put a five-step pilot plus 100 more steps and 75-task validations
every five steps at **$153** with a threefold allowance under nominal
sampling, or **$203** at 1.5 times nominal. Those projections are not a
reliable long-run budget: the v11 pilot sampled 4.3 times nominal, and the
roughly $194 discretionary ceiling after the $325 reserve does not cover
the higher projection. Reprice the five-step pilot from actual r8 usage,
then use its measured sampling and posted charges before considering a
long run.

## Search teacher versus two-probe signal

Search24 is the stronger measured **game policy** and may be a better source of
shot demonstrations than the old self-play continuation. Its candidate
generator currently sets side spin, top spin, and elevation to zero, and its
immediate shot score is not a validated full-game value target. Earlier
search-continuation outcomes changed winner for 27/75 fixed states when the
search budget changed from 8 to 24. A direct reward for matching search's
angle or power could teach a narrow zero-spin habit without establishing
better full-game play. The model must continue to emit its full unrestricted
v3 shot JSON at training and inference.

The next teacher experiment begins with an **offline quality gate**: compare
search24's advice with guarded outcomes on hash-disjoint states and verify
reward variation among unrestricted model shots. Only after that check should
a short search-guided RL collection pilot use the ordinary league-v4
observation and full v3 JSON. Search advice stays private to grading; no
search hint appears in the actor prompt. Evaluate any resulting checkpoint
without search assistance against both step 49 and search24 on paired fresh
racks, including foul rate, called pots, spin use, and both seats. Keep the
output continuous and fully expressive; do not turn search's finite candidate
list into the model's action space.

## Current training decision, 2026-11-26

The first SFT dataset is now finalized on Trajectory: 11,726 clean native
v4 one-shot examples for training and 621 guarded v9 examples held out. The
zero-step validation-only baseline failed with an internal Trajectory error,
although its payload audit passed. A one-step, validation-disabled recovery
probe **succeeded** with a real optimizer metric and deployable new checkpoint.
The [20-update, batch-four pilot](https://platform.trajectory.ai/sf-hackathon/models/trn_b67337193e3a422386ecfb11995e4257) was cancelled after it ingested 3,839 source examples and remained at zero optimizer steps for more than ten minutes. The [batch-one fallback](https://platform.trajectory.ai/sf-hackathon/models/trn_12007545981f4e06986ac2aa41e1772f) began from the playable step-49 checkpoint with a 5,242,840-token model-context allocation estimated at $10.77 under a $20 allowance. It completed 11 real optimizer updates, then failed with an internal Trajectory training-stage error. Its last deployable checkpoint was evaluated as an exploratory candidate. At the post-failure billing snapshot, the fallback cost $5.9072; the cancelled batch-four charge had not posted. The cost gates retained the $325 base reserve plus $75 for possible delayed batch-four billing.

This SFT source is mainly easy called pots: the audited positive examples have
no scored safeties or side spin and little power variation. Therefore the
batch-one run was a **method and game-transfer pilot**, not a validated broad
shot-control curriculum. Its committed step-11 checkpoint completed the frozen
1,200-shot [screen](sft_step11_shot_gate_report.json) with no credible gain:
mean reward **0.504350** versus **0.504339** for step 49, paired difference
**+0.000012**, 95% rack-bootstrap interval **[−0.005893, +0.005571]**. Called
pots fell from 497 to 494 and fouls rose from 117 to 120. The 80-game league,
fresh paired full-game gate, and direct Claude/GPT matches will not run for
this checkpoint; see [the completed gate](SFT_PROMOTION_GATE.md). A longer SFT
continuation needs a new design and its own evidence and budget check. The
playable step-49 checkpoint remains active.

The [offline diverse collection prototype](diverse_collection_v1) adds
reachable safety and side-spin position states alongside varied breaks with a
private guarded physical reward while retaining free angle, power, spin,
elevation, intent, and cue placement. Its balanced 21-task diagnostic is
staged but not submitted. The existing
SDK cannot upload local search24 examples directly into an SFT dataset; it
must collect managed model responses first. Actual native safety yield, class
balance, side-spin utility, cost, and full-game transfer are unproven. See
[the collection plan](diverse_sft_collection_plan.md) before approving any
longer rare-action collection run.

## Two-probe pilot decision and next route

The [five-step two-probe pilot](https://platform.trajectory.ai/sf-hackathon/models/trn_315602968da747ada47f4893276da893) completed five optimizer steps and passed its native signal audit, but its checkpoint failed the predeclared independent improvement gate. On 60 untouched test states, the [strict report](decision_probe_v2_checkpoint_report.json) found **0.467000** mean decision reward versus **0.484833** for the step-49 baseline, a paired difference of **−0.017833** with bootstrap 95% interval **−0.160000 to +0.123833**. This is a one-trainable-shot score with a frozen full-game continuation. No candidate full-game gate or promotion follows. Step 49 remains the playable bot and the checkpoint measured against Claude and GPT.

The installed Trajectory SDK supports SFT on Qwen3.6-35B-A3B, but its dataset API accepts model trajectories from training runs as training examples; it has no direct search-shot or JSONL demonstration upload. A viable search-guided route is a short RL collection pilot that privately scores the model's unrestricted v3 shots against search24, then adds only high-quality captured model trajectories to a Trajectory dataset for optional small SFT. This is selected self-distillation, not direct imitation. First verify that model samples have reward variation, the teacher's advice improves actual guarded outcomes, train and test states are hash-disjoint, and projected cost leaves the reserve. Fresh paired full games still decide promotion. Search24's zero-spin, no-safety action style is a reason to grade outcomes instead of rewarding exact action imitation.

## Post-break v4 route, 2026-11-27

The corrected [v4 full-control spec](diverse_collection_v4/README.md) and its
[256-shot native screen](diverse_v4_postbreak_native_sample_report.json) are
complete. Independent replay confirmed all cloud grades and all ten
predeclared signal gates: 11/24 training tables varied both clean-shot hybrid
reward and terminal winner (five safety, six position), compared with six on
the same tables under v13. Useful side spin on retained pots appeared in
three training and two held-out position tables. Physical defensive leaves
appeared in eight training and two held-out safety tables, though no response
explicitly called `intent: safety`. These observations justify a small
optimizer pilot, not a claim of a stronger game policy.

The staged [ten-step GSPO pilot launcher](diverse_collection_v4_pilot.py)
starts from the exact playable step-49 checkpoint and retains continuous
angle, power, spin, elevation, intent, pocket call, and legal cue placement.
The posted 256-shot sample bill is 0.0495373635 credits; four v4 diagnostics
posted 0.0030956383. Its conservative estimate is **19.276078288 credits**
under a **70-credit reserve**, pricing 3,200 possible training attempts and
64 validation attempts at 3× the highest measured per-shot diagnostic rate
plus 10 optimizer credits. Trajectory has no dollar or rollout auto-stop.
The pilot remains unsubmitted until a current wallet check and full native
preflight pass.

Any pilot checkpoint must beat the frozen playable step-49 model in the
[same-prompt v14 full-game gate](hybrid_checkpoint_gate_v14/README.md), which
uses both seats and fresh post-break and varied-break racks. A long run needs
its own measured pilot cost, a current wallet, and the 150-credit margin; the
strict old-wallet arithmetic leaves only 32.7272 credits after all current
holds and the pilot allowance. The prior 100-step self-play stage billed
92.401714 credits, so its price cannot simply be reused as authority to
start a new 100-step run.

## Broad-state continuation and budget, 2026-11-27

The user supplied a current 542.04-credit `sf-hackathon` balance, and the
preflight passed twice. The [v4 ten-step pilot](https://platform.trajectory.ai/sf-hackathon/models/trn_b07b1d247325418f84588877df4d80e2)
is now running in Trajectory from the step-49 weights; its first three
optimizer steps have completed. This pilot tests whether v14's observed
clean-shot reward variation turns into useful updates. It is not the longer
run and its eight-task internal validation cannot establish game strength.

The [v5 broad curriculum](diverse_collection_v5/README.md) is staged locally.
It uses 6,000 distinct physically reached v6 train tables across 15 phases,
36 original v1 states, and seven extra samples of each of 24 rare post-break
safety/position states, for 6,204 train tasks. The default 312 held-out tasks
come from disjoint rack seeds, rule states, and geometries. A smaller 66-train,
42-test spec is available for a native screen before full upload. Both use
the full playable v3 action, guarded `Game.play`, public v14 observation, a
foul guard, and a 90% fixed-search24 terminal outcome plus 10% physical
successor quality. Six focused tests passed. Its outcome reward still depends
on the chosen fixed search continuation, so independent games against the
frozen step-49 bot and then GPT/Claude are mandatory before promotion.

A separately versioned [v15 compact prompt](prompt_v15/README.md) preserved
the full action and public state but saved only 3.05% message-body tokens on
75 held-out states with one cached Qwen tokenizer. Prior prompt rewrites had
no verified game gain; v15 has no same-checkpoint game result. Keep v14 for
this training route until such a comparison passes.

The [current credit envelope](CREDIT_BUDGET_2026_11_27.md) reserves 70 for
the already-running v4 pilot, 100 for conditional finite v5 training stages,
100 for independent game evaluations, 89.0928 for unsettled SFT exposure,
0.22 for earlier direct prompt calls, and 150 as margin, leaving 32.7272
uncommitted from the fresh wallet anchor. The completed prompt and diagnostic
allowances were retired before allocating the v5 envelope. This is planning
arithmetic, not a provider-enforced cap. Before scaling v5, inspect the v4
pilot's actual eligible-group yield, posted charge, validation and game
result, then physically replay a native v5 screen on new states. Start longer
training only as finite priced stages whose total stays inside the envelope.
