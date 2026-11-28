# Local side-spin and safety prompt candidate (v14)

`from prompt_v14 import observation` appends bounded, guarded physics advice to
the established league-v4 game observation. It is local and opt-in; no Trajectory
spec, training job, or playable server uses it yet.

It reuses `prompt_v13.advisory.search` without changing its candidate generator
or 32-simulation limit. A side-spin example appears only when both that shot and
its otherwise identical zero-spin shot were simulated as legal called pots and
the side-spin version raised the actor's next direct-pot access by over 0.01.
A safety appears only when a clean turnover lowered the opponent's next
direct-pot access by over 0.05 compared with immediately handing over the
unchanged table. Those examples appear before up to two distinct called-pot
examples. The access measure is a geometric proxy, not a game-win probability.

The shot schema remains the full v3 player contract: any legal angle, power,
side and top spin, elevation, cue placement when available, called ball and
pocket, or safety. The report only describes examples found in a bounded
search. Absence of an example means this search did not find a qualifying one.
Break observations remain byte-for-byte identical to league-v4.

The search reconstructs its state from the actor-visible phase, placement,
group, and balls only. It does not use dataset scenario labels, witness shots,
private rewards, or future game states. It uses the same guarded simulator and
strict parser as the playable game. No inference or training gain is claimed;
the candidate needs a same-weight prompt gate before use.

Run focused checks with `uv run python -m unittest tests.test_prompt_v14 -v`.
