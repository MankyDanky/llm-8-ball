# Offline state/action candidate

This package adds one optional output representation for regular called pots.
The model may keep using the existing absolute `angle_deg` format. Alternatively,
it may use `aim_offset_deg` instead of `angle_deg`; zero means the geometric
ghost-ball line for its declared `call_ball` and `call_pocket`, measured from its
actual cue position. The parser converts this offset to `physics_v2.engine.Action`
and then invokes the unchanged strict v3 validator. No action is restricted:
absolute angle, power, both spins, elevation, cue placement, all legal calls,
breaks, banks, kicks, and safeties remain available. The browser's existing
absolute-angle action can still be used without translation.

The prompt candidate preserves the v3 dynamic state, rule lines, all 12 advisory
hints, and system prompt. Its regular-shot text adds only the optional relative
form. It is deliberately separate from changes to coordinate precision, hint
filtering, or reward, so a same-checkpoint prompt/action A/B can identify any
effect. The v3 prompt has a history of full-game regression when hints were
changed; this candidate must not become a training or inference default solely
because the parser equivalence tests pass.

The current v8 league observation supplies all dynamic positions, phase, cue
placement, both groups, legal first-contact balls, and the shot number. The
browser's physical controls map to the same `Action`; the model has at least
as much numeric range as the player UI. Observation quality still has limits:
the game stores ball centers to five decimal places while v3 prints four; the
text names pocket centers but omits pocket radii and cushion/jaw geometry; and
the full rail-after-contact and wrong-pocket eight-ball loss rules are omitted.
For the 40 distinct held-out league openings, the first 12 v3 hints contained
184/480 cuts over 90 degrees and 33/480 cue lanes blocked by another ball.
These hints are advisory, but they occupy attention and can be misleading.
Changing them requires its own ablation because earlier filtered-hint prompts
degraded complete-game results.

Before cloud training, stage a versioned harness with only learner turns using
this prompt/parser, keep the frozen opponent on its original prompt, and compare
against the exact v8 control on the same paired openings and checkpoint. Check
native grades, wins, fouls, invalid calls, relative-angle use, and the complete
shot outcome distribution. If the form earns a clean gain, train/evaluate with
the identical v9 prompt and action parser; the browser can decode the result
back to its existing physical action before animation.

Local contract check:

```sh
uv run python -m unittest tests.test_state_action_v9 tests.test_v3_schema -q
```
