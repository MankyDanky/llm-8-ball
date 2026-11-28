# V9 strategic full-game candidate

This is an **offline candidate**, not an uploaded Trajectory run. It starts from
the same 500 train and 40 held-out post-break openings used by v8. Every
opening is played from both learner seats. The held-out opponent remains the
frozen playable step-49 deployment, so a new checkpoint can be compared with
the existing champion on the same racks and seats.

## What changes

- `league_v9.harness` calls the existing v4 full-game loop and v3 strict shot
  parser. Angle, power, both spin axes, elevation, ball-in-hand cue placement,
  called ball and pocket, and safety are all available exactly as in the
  playable game. It stages the v8 guarded Pooltool resolver.
- The terminal result still dominates. The scalar is `0.8 × outcome + 0.2 ×
  mean actor-shot quality`. A loss scores at most 0.2, a draw scores 0.4–0.6,
  and a win scores at least 0.8.
- The shot-quality term measures the **actual next state** after `Game.play`.
  A legal called pot gets credit for leaving an accessible next legal pot,
  including a newly legal eight. A legal safety gets credit for denying the
  opponent a clear direct pot. Fouls score zero and a legal eight finish scores
  one. This uses `physics_v6.reward.next_pot_opportunity`, a cheap geometry
  proxy; banks and complicated defensive replies are not modeled by that
  proxy. The native reward explanation records each actor shot's component.
- Train opponents are assigned by opening to four equal buckets: frozen step
  49, frozen step 150, a replaceable frozen champion, and physics search. The
  default champion is step 49, giving the same effective 50/25/25 mix as v8.
  After a checkpoint wins a gate, a new immutable spec can point the champion
  bucket to that checkpoint. This is snapshot self-play; each opponent stays
  fixed throughout a stage.

## Why a short pilot comes first

V8's 50-step run consumed 876 completed training trajectories and produced
205 used task groups, 42 no-signal groups, and six discarded groups. Its
step-50 independent full-game evaluation won only 41/80 games versus 40/80 for
the source checkpoint. V8's `0.08 × mean shot quality` term could change a
game reward by at most 0.08 and rated every legal safety only 0.06 regardless
of its defensive value. V9 increases the tactical signal, but a full-game
scalar still gives every actor turn the same final outcome. A later single-shot
or short-horizon stage can use `strategic_shot_reward` to assign that signal
to one trainable decision at a time. The v9 full-game stage should be started
only after the new signal survives the gates below.

The v8 internal step-10 validation scored 0.591675 on 80 games, while an
independent evaluation of the committed step-10 checkpoint scored 0.511622 on
the same spec and inference settings. The cause is not isolated from the SDK's
aggregate validation record. A single internal validation peak is therefore
insufficient to choose or promote a checkpoint.

## Pre-spend and pilot gates

1. Run `uv run python -m unittest tests.test_league_v9 tests.test_league_v9_run -v`
   and `uv run python league_v9_run.py plan --stage pilot`. The tests compare
   actual shot histories and final state with the v4 game, prove reward outcome
   ordering, inspect both-seat task pairing, and import the guarded resolver
   from a staged runtime.
2. Before cloud training, use `league_v9_run.py upload` to create a **new
   immutable v9 spec** and `league_v9_run.py diagnose --all` to run native
   diagnostics for every train opponent in both seats and the held-out
   opponent in both seats. Confirm `ENV_DONE`, one native reward, no parser
   errors, and the expected runtime hash. Run the step-49 source checkpoint on
   all 80 held-out games with `league_v9_run.py baseline --source-training-id
   ... --source-checkpoint-id ...` as the same-spec baseline. The launcher
   refuses to train until all ten diagnostics and this baseline pass.
3. Start a costed 20-step pilot from step 49 with a fresh optimizer and a
   `1e-5` learning rate. The launcher's default is GSPO batch 4, group 8,
   concurrency 40, with 80-game validation every five steps. Inspect optimizer
   steps, completed/eligible/no-signal groups, fouls, called pots, win rate,
   and bill. Use `group_size=8` if the measured pilot cost permits; that gives
   a more stable within-task comparison than v8's four samples.
4. Independently evaluate a **committed** checkpoint on the complete 80-game
   held-out set. Repeat a promising checkpoint on an additional disjoint
   post-break set and then run both-seat full games against Claude and GPT on
   the guarded direct-match runtime. Promotion requires a credible game-level
   gain without an increase in invalid shots or fouls. Do not rely on the
   training validation mean alone.
5. Only after those gates, continue in paid stages and refresh the champion
   snapshot. Keep a fixed step-49 anchor in the train mix and a separate
   frozen held-out benchmark to detect regression. A 100–300-step stage needs
   a fresh billing check and explicit stage budget before submission.

This reward and curriculum **do not guarantee** an improvement. The v4 shot
stage previously improved a one-shot score without increasing game wins; the
held-out full-game and direct-opponent matches remain the decision criteria.
