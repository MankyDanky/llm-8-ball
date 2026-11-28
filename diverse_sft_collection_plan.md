# Diverse full-control SFT collection route (SDK audit, 2026-11-26)

This is an offline design audit; it has made no Trajectory cloud changes.

## Implemented offline diagnostic collector

`diverse_collection_v1/` now contains a self-contained Trajectory spec, a
one-response native harness, a guarded outcome grader, a source-hashed task
manifest, and a witness-free staging function. Its frozen pilot has 12 each
of fresh playable varied breaks, reachable closed-group defense positions,
and reachable side-spin position plays in train, plus 4 each heldout. IDs
cycle break/safety/position, so a three-task prefix remains balanced. All
regular positions come from separately seeded actual `Game.play` histories.
Each safety state has own direct-pot opportunity <=.05 and opponent
opportunity >=.25; a private preflight shot proves at least one legal clean
turnover reduces opponent opportunity by >=.15 to <=.50. Each position-play
state has a private witnessed legal called pot that retains the turn, and its
otherwise identical zero-side-spin shot also pots and retains. The side-spin
shot leaves >=.15 higher direct-pot opportunity for the same player and
moves the cue ball >=.05 m relative to zero side spin. Each selected witness
survives at least 3 of 4 small angle/side-spin perturbations. These private
shots are in `selection_witnesses.json` for local audit and are deliberately
excluded from the staged actor runtime and prompt.

The model still chooses every v3 physical control, cue placement where legal,
and pot or safety intent itself. A response is graded from actual guarded
`Game.play`: a legal useful break with >=.30 m average remaining-object spread
or a potted ball earns >=.82; a clean physical defensive turnover satisfying
the opportunity-drop test earns >=.82; a retained called pot with the
verified side-spin successor advantage earns >=.82; a legal game win earns
1.0. Safety intent or a nonzero spin value alone earns nothing. The zero-side
comparator preserves angle, power, top spin, elevation, cue placement, and
called ball/pocket. Schema errors score zero; solver failures mark
`ERROR`, and truncations mark `TRUNCATION`, so `reward_threshold=.78` plus
`no_errors` can import only completed high-scoring native responses. The
opportunity proxy is a local defense signal, **not evidence of a full-game win**.
Before any extended collection or SFT promotion, audit fresh full-game paired
continuations against the frozen baseline on heldout racks. Fixed continuation
outcomes varied materially with search budget in the prior v11 audit, so a
single rollout cannot certify strategic improvement.

Local checks passed: all 16 private safety witnesses replayed with reward
.8764–.94 in train and .882665–.920827 heldout; all 16 side-spin position
witnesses replayed with physically positive comparator margins (minimum
opportunity gain .166459) and 3/4 or 4/4 perturbation passes; a center-hit
full-control break replayed at .860591; 4 unit tests passed; and the staged
runtime replayed both a guarded break and a side-spin position shot. Geometry of all selected tasks
was checked against every existing JSONL ball-table source and the source
file hashes were frozen in the manifest. No Trajectory cloud calls occurred.

The spec is a **48-task diagnostic**, not a balanced long-run SFT source.
After a managed diagnostic, measure actual generated actions and accepted
imports by `scenario`, `intent`, physical power/spin, unique state, and source
run. The old decision-v11 run scored zero safety examples in 1,488 graded
attempts despite a safety-capable prompt, so a better reward cannot by itself
create safety examples. Require native `intent=safety` examples that actually
pass the physical defense test before scaling. If absent, improve the shared
playable observation or source policy and run another diagnostic. Side spin
still has no positive **model-generated native trajectory** evidence; the
local witness proves only that the physical state admits a useful shot.
Require positive native side-spin examples that pass the paired zero-side-spin
replay before any SFT import. The SDK cannot balance
classes after arbitrary trajectory import, so keep rare-action collection in
a distinct source run and audit finalized dataset membership exactly.

## SDK constraint

The installed SDK's `Client.datasets.add_trajectories` accepts source
`training_run_ids` into the train split and `eval_run_ids` into heldout, using
only `reward_threshold`, `no_errors`, or `best_per_task` filters. Its
`Client.sft.train` accepts a finalized `dataset_id`, not JSONL or individual
shot records. `Client.trajectories.log_event` records application events but
does not add a model response to an SFT dataset. Therefore the locally
computed search24 shots cannot be uploaded as SFT demonstrations through this
supported SDK. Search24 can act as a private critic, state selector, or game
opponent while a managed model produces the trainable response itself.

## Why the existing dataset is insufficient for a long run

The current v4 import has 11,726 native train members from the cancelled
one-shot run. The frozen 120-shot audit found only pots, no side spin, no
safeties, and power 0.005–0.375. The v9 120-shot sample likewise found only
pots and zero side spin. This is partly structural: v3 `grade_shot` gives a
legal safety 0.06 and an ordinary legal break at most 0.50, so the current
`reward_threshold=0.78` source selection cannot include either. Eight-on-break
wins can score 1.0, but the v9 source audit found only eight positive break
attempts from two states. SFT on this source alone may help called-pot
geometry, but it cannot be described as broad shot-control training.

## Supported collection design

1. Build a **one-trainable-shot** spec. The model receives the same playable
   league-v4 observation and full v3 shot JSON contract: free angle, power,
   side/top spin, elevation, permitted cue placement, called ball/pocket, and
   safety. The model's response goes through `chat.completions.create` with
   `x_trajectory_id`; private guarded `Game.play` supplies the actual physics
   and legality. No teacher action or finite choice menu enters the actor
   prompt.
2. Select distinct train/test positions from genuinely varied, reachable
   games. Include legal breaks, no-easy-pot positions with an opponent
   opportunity, position-play shots where cue follow/draw or side spin changes
   the next shot, hard cuts/banks, ball in hand, and legal eight-ball finishes.
   Freeze physical-geometry hashes and exclude all existing evaluation racks.
   Before any cloud run, search locally for feasible shot outcomes in each
   stratum; discard positions whose desired skill is not physically useful.
3. Grade **outcomes** instead of giving points merely for a nonzero control.
   A useful break must be legal and create a pot/spread or a game win. A useful
   safety must be legal, turn the opponent over, and materially reduce their
   best legal shot compared with the pre-shot position or a neutral reference.
   Position/spin credit requires an actual called pot and better guarded
   successor opportunity than the same shot with zero side spin while all
   other controls are held fixed; re-simulate both
   under the guard. A legal eight-ball finish scores highest. This permits
   zero spin whenever it is the better shot and preserves the player's full
   action set. Validate the proxy against short continuation or paired games
   before treating it as a strategic reward.
4. Run a small managed diagnostic for every stratum, then a short, costed RL
   **collection pilot** from playable step49 with 1–1.3 sampling temperature.
   Inspect native `ENV_DONE` endings, schema-valid actions, actual break/safety/
   spin/power counts, physical replays, reward variation within task groups,
   and cost per completed example. A long collection run requires observed
   yield of genuinely useful rare actions; a scalar reward alone is not proof.
5. Import the resulting **training run** into a new draft SFT dataset with a
   high reward threshold. Add the existing v4 source as a separate operation
   using its own threshold if helpful. The importer cannot select arbitrary
   trajectory IDs, so audit exact resulting membership and source mix before
   finalizing. Avoid letting 11,726 near-duplicate easy pots drown a small
   rare-action pool; one option is to import the old run with
   `best_per_task` (one attempt per source task) and audit every selected
   reward, then add the rare-action run with its own threshold. Do not rely on
   `best_per_task` alone to ensure quality, since it has no minimum score.
6. Run zero-step heldout loss, then a small SFT pilot. Evaluate the SFT
   checkpoint on 1,200 guarded shots and paired fresh full games against
   step49 in both seats, including breaks, fouls, safeties, shot-control use,
   and winners. Promote or extend only if a predeclared full-game lower
   confidence bound shows improvement. Direct Claude/GPT matches follow a
   positive independent gate.

## Cost and stop rules

Historical one-shot Qwen3.6-35B-A3B runs posted roughly $24.89 for 204 steps
(v4) and $3.2574 for 25 steps (v9), approximately $0.12–0.13 per step in
those runs; current pricing and sampling may differ. A short 21-step
collection pilot (18 train, 3 heldout; one complete scenario cycle per 3
tasks) should reserve **$25 including diagnostics**, over three
times the straight-line v9 training estimate, then recompute from its
itemized observed charge. Full-game rollouts have been far costlier, so the
collection spec should make one trainable model call per task. The latest
recorded posted aggregate of $482.43 leaves only about $192.57 after the
existing $325 reserve against the user's reported $1,000 starting credits;
the ongoing SFT and prompt experiments have allowances of $100 and $60.
Those are commitments, not charges. Launch another paid pilot only after
their actual costs settle and the combined allowance still fits. Trajectory
does not expose a verified wallet balance or a provider-side dollar stop in
this workflow.

At the currently recorded figures, $192.57 remains after the $325 reserve.
If the existing $100 SFT and $60 prompt allowances remain committed, only
$32.57 is unallocated; a $25 collection diagnostic would leave $7.57. That
does not fund substantive heldout or full-game evaluation. Recalculate from
posted charges and unspent commitments after the current one-step SFT probe;
do not launch the collector until the required pilot **and** independent
evaluation both fit inside the reserve-adjusted budget.

The immediate recommendation is **finish the tiny SFT pilot and prompt A/B,
then stage this rare-action collector offline and preflight it against local
physics before spending more**. A much longer SFT run on the present
pot-only dataset has no evidence that it will teach the missing controls.
