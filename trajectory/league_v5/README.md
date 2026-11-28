# League v5 learner-observation experiment

This is a versioned prompt experiment. It keeps
the exact frozen `league_v4/openings.jsonl` file: 500 distinct training and 40
held-out legal post-break tables, each played in both seat orders. It imports
the v4 game creation, action parser, opponent classes, shot quality and match
reward. The frozen opponent receives the original v4 observation on every
turn. Only the trainable learner sees `physics_v5.prompt.render_prompt`.

The package includes the current `play/server.py` so the denser cue-placement
fallback after a scratch matches the playable game. That fixes a rare transition
edge case relative to the already-uploaded immutable v4 runtime; it can change
some completed-game outcomes in that edge case. This difference must be kept
in mind when comparing historical v4 league evaluations to future v5 ones.

`league_v5.spec.build_spec(opponent="frozen", deployment_id="dpy_...")` and
`league_v5.packaging.stage_runtime(destination)` construct a versioned
manifest and Docker context locally. Neither function uploads or launches
anything.

The first evaluation should use the **same v3-trained checkpoint** and frozen
opponent on all 80 held-out v4 league tasks. A v3-trained policy may rely on the
old 12-row hint format, so its immediate performance with up to six clear v5
hints may change in either direction. The revised v5 learner observation never
displays a blocked cue or object lane as a direct-pot hint; the frozen opponent
still sees its original prompt. Inspect native completions, invalid
shots, fouls, wins, and paired opening outcomes before a v5 training pilot.
Prompt-only transfer is a safety check, not proof that v5 is easier to train.
