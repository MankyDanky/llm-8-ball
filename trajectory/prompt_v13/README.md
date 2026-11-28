# Opt-in guarded search advice (v13)

`from prompt_v13 import observation` is a drop-in replacement for
`league_v4.harness.observation(game, shot_number)`. It keeps the exact league-v4
match state, rules, ball positions, and unrestricted v3 JSON shot schema. On a
regular shot, it appends a short report from a bounded local physics search.
Break observations are byte-for-byte identical to league-v4.

The search sees only the actor-visible phase, placement, group, and ball
coordinates. It uses the existing direct-pot geometry, strict v3 parser, and
the same guarded Pooltool simulator/scorer as the playable game. It tests at
most **32** shots: diverse direct pots, nearby aim and low-power variations,
center-hit defensive shots, then side-spin variations of successful zero-spin
pots. The report can show up to three distinct called pots, one clean safety
that lowers the opponent's next direct-pot access by over 0.05, and one
side-spin shot that raises the actor's next direct-pot access by over 0.01
compared with the same zero-spin shot. Each displayed action was physically
simulated and accepted by the v3 parser. Solver failures are counted and
omitted, rather than presented as fouls.

The model can still choose **any** legal angle, power, side/top spin, elevation,
cue placement, called ball/pocket, bank, kick, or safety. The search examples
use level cue and zero top spin, except the displayed side-spin variations;
they do not cover the full action space. The access measure is a geometric
proxy and has not been shown to improve match wins. A side-spin gain is a
measured change in that proxy, not a claim of higher win probability.

## Local audit

Run:

```sh
uv run python -m unittest tests.test_prompt_v13 -v
uv run python -m prompt_v13.audit
```

All four focused tests passed. They check public-state-only inputs and
non-mutation, physical parity of pot/safety/spin examples against `Game.play`,
full v3 controls, and exact break-prompt preservation. The reproducible
[audit report](audit_report.json) found, across **70 held-out regular decision
states**, a called-pot example in 56, an effective defensive access drop in
44, and a positive side-spin access gain in 14. There were zero guarded
physics failures. Search averaged 24.4 simulations and 0.13 seconds on this
local machine (max 0.53 seconds). The advisory added 1,025 characters on
average; the largest complete observation was 4,904 characters. These are
character and local runtime measurements, not token charges or managed-worker
latency. The separately audited 32 rare, witness-selected states are useful
coverage checks but not representative game positions; 8 of their 16 position
states had a positive side-spin example.

## Staging and promotion

The module is local and opt-in. The playable server accepts
`--shot-spec v3 --bot-prompt prompt-v13`, while its default and the running
step-49 browser game remain on league-v4. The exact training system and user
messages were checked through a local-model inference request. A staged runtime
must package `prompt_v13/__init__.py` and `prompt_v13/advisory.py` together
with the existing `league_v4`, `physics_v2`, `physics_v3`, `physics_v6.reward`,
`physics_v8.guard`, and `play.server` dependencies. Training and inference
must use the same observation function and guarded physics. Before training or
switching the playable bot, run a small managed diagnostic and a paired
same-checkpoint full-game comparison against league-v4 under a capped budget.
