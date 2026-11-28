# Precise-geometry shot observation candidate

`prompt.py` and `planner.py` keep the v3 action schema, system prompt, ball
order, Pooltool physics, and scoring. They change only observation serialization
and advisory hint geometry:

- Ball coordinates print to five decimal places, the exact precision stored by
  `Game.play` and all v3/v4/v6 task files. In v4 tasks, 277,884 of 314,652
  coordinates have a nonzero fifth decimal digit, so the old four-place prompt
  discards state data.
- Pocket centers print to six decimal places. The old three-place values differ
  from Pooltool's centers by 0.325–0.688 mm, depending on the pocket.
- Ball-in-hand and break instructions show the strict cue-center bounds and
  0.058150 m object-ball clearance enforced by `valid_cue_position`. The old
  "one ball diameter" instruction omitted the extra 1 mm clearance. The listed
  cue location is identified as movable in these modes.
- Every ball-in-hand hint now displays a cue placement that remains legal at
  the printed six-decimal precision. If no legal placement exists among the
  sampled straight-in spots or the original cue location, that hint is
  omitted. Object-lane blockers are calculated after moving the cue, so the
  old cue position cannot appear as a false blocker. Across the v4 task file,
  3,819 of 20,292 displayed ball-in-hand hints omitted cue coordinates, 72
  falsely treated the old cue as an object-lane blocker, and nine came from an
  illegal fallback cue position. The candidate retains 20,283 hints and no
  regular ball-in-hand state loses all hints.
- The regular-shot instructions now state the existing rail-or-pot-after-contact
  foul rule and the wrong-pocket 8-ball loss. The v3 text omitted both, even
  though `physics_v2.engine.score` has always enforced them.

This is an offline observation candidate, not a trained improvement. A prompt
change can shift a previously trained model's behavior. `league_v7/` now
provides paired 80-game v4-control and v7-treatment evaluation specs using one
runtime and the same checkpoint, frozen opponent, opening IDs, action parser,
and reward. Evaluate both with complete native grades before a training pilot
or any prompt promotion. Use paired full-game matches to judge playing strength.
The candidate adds about 265 characters on fixed-cue regular test states and
434 on ball-in-hand test states, so check truncations at the chosen token cap.

Run the local checks with:

```sh
uv run python -m unittest tests.test_v7_prompt -v
```
