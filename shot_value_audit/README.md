# Search24 successor shot-value audit

Run `uv run python -m shot_value_audit.audit`. This reads the completed native
Trajectory calibration and checks all 120 first responses against its strict
replay report. It then replays each of 31 unique first actions through the
guarded playable physics. The proposed reward observes only the first physical
transition and one deterministic private search24 shot from the successor:

- first-shot foul: 0; terminal win/loss: 1/0;
- otherwise: `0.7 * transition_quality + 0.3 * successor_search_value`.

`transition_quality` is the existing rule-aligned immediate score. The
successor search value is 0.7 for a legal called pot plus 0.3 for avoiding a
foul, viewed from the actor's seat. The actor still has the full v3 action
controls and the unchanged league-v4 observation. The terminal winner is read
only for the audit, never for the proposed shot reward.

The result is **no-go**. At the predeclared 0.05 within-state spread threshold,
only 2/15 states separate distinct valid actions (target 8/15). Among 10
within-state pairs of different first actions with different empirical full-game
win rates, the reward agrees on 2, disagrees on 5, and ties on 3. Five
identical first actions have mixed game outcomes because later model decisions
vary. The existing transition score alone separates only 1/15 states. These
calibration test states must not be selected as training data based on their
measured outcomes; assess any future candidate on fresh sealed states.
