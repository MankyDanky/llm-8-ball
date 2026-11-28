# Guarded varied-break direct matches

This evaluation-only spec compares the **currently playable Qwen step-49 model**
against Claude Sonnet 5.5 and GPT-6.1 Sol. Each opponent plays 100 full games:
50 fresh, physically varied legal break racks in both actor seats. The sealed
break gate uses seeds 1,300,000,000–1,300,000,099; this direct-match dataset
uses disjoint seeds 1,500,000,000–1,500,000,049. No training tasks exist.

`make_varied_break` from `play/rack.py` generates every rack. The runtime
packages the same code byte for byte, plus the frozen v8 guarded Pooltool
physics, `Game.play`, league-v4 observation, v3 full-shot schema/prompt, and
inference settings from the previous direct matches. The first turn is
`phase=break`, with cue placement behind the head line. Both players can use
angle, power, side/top spin, elevation, cue placement when legal, called shots,
and safeties. The model that controls player 0 takes the break. Each rack is
paired with the actor in player 0 and player 1, so each model breaks 50 games.

The native reward is the match outcome: 1 actor win, 0 Qwen win, 0.5 draw at
the 80-shot cap. The strict report requires 100 native `ENV_DONE` trajectories,
exact task/rack/runtime/inference identity, and coherent winners and 8-ball
events. It reports paired-rack bootstrap intervals, seat splits, legal versus
foul 8-ball finishes, 8-on-break, invalid shots, and one-shot share. A legal
8-on-break is possible under this simulator's rules, so the report measures it
instead of assuming all one-shot games are invalid.

Local validation:

```sh
uv run python -m unittest tests.test_match_cloud_break_v11 -v
uv run python match_cloud_break_v11_run.py check
```

Cloud commands, if authorized for use after review:

```sh
uv run python match_cloud_break_v11_run.py diagnose
uv run python match_cloud_break_v11_run.py status
uv run python match_cloud_break_v11_run.py upload
uv run python match_cloud_break_v11_run.py eval --model all
uv run python match_cloud_break_v11_run.py report --model all
```

`diagnose` submits one game for each seat. `upload` requires both native
diagnostics to complete, and `eval` requires the ready uploaded spec. IDs are
saved in `.trajectory-match-break-v11-state.json`; retries use deterministic
idempotency keys. No command trains, changes the playable deployment, or
mutates the sealed break gate.
