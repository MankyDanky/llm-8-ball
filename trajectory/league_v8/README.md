# V8 mixed-opponent 8-ball league

The v8 spec keeps the v6 opponent mixture, paired train/test openings, v4 shot
prompt, full angle/power/spin/elevation/cue-placement controls, game rules, and
reward. It changes one Pooltool failure mode: if the event detector reports a
ball-cushion contact while the ball is already separating from that cushion,
the cushion applies no impulse. The event is excluded from rail/foul scoring.
Approaching collisions still use Pooltool's original Stronge compliant solver.

The staged runtime keeps an exact copy of the original `physics_v2/engine.py`
as `physics_v2/_v8_original_engine.py`. Its `physics_v2/engine.py` shim exposes
the guarded `simulate` and `score` functions to the existing game and league
imports. The staging package pins the exact original `play/server.py` and
`physics_v2/engine.py` bytes used by the uploaded v8 spec; later playable
prompt changes cannot alter its runtime digest. Local physics and the
previously uploaded v6 runtime are untouched. The browser game needs to select
the v8 physics candidate at inference if a model trained here is deployed.

Run local checks and inspect the plan before cloud submission:

```sh
uv run python -m unittest tests.test_physics_v8_guard tests.test_league_v8_spec tests.test_league_v8_run -v
uv run python league_v8_run.py plan --stage pilot
```

No v8 cloud run is created by these commands. The launcher requires eight
native task diagnostics and a full 80-game baseline for the selected source
checkpoint on this exact spec before training. A direct-match evaluation
against Claude and GPT still needs separate full-game Trajectory tasks after
a new checkpoint is ready.
