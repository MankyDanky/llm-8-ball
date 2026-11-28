# Seeded v5 presentation mini-screen

This is a bounded **signal check**, not a training job. It uses the frozen
step-49 playable checkpoint on eight pinned v6 tables, with four separate
Trajectory tasks per table. Each task gets one response at temperature 1.
The public table SHA and repeat index determine a logged presentation seed.
That seed rotates only the order of existing physically checked v14 examples
and one optional exploration cue. The v4 public state facts, full v3 shot
schema, exact `Game.play` physics, and v5 90% terminal plus 10% tactical reward
remain unchanged. The same `observation(game, shot_number, repeat_index)`
function is the inference mapping; a playable client may ask for multiple
seeded candidate shots and physically score them before choosing one.

The eight source IDs, split labels, prior foul counts, and five frozen pass
conditions are in `spec.py` and `diverse_collection_v5_seeded_screen.py`.
Passing would justify a separately frozen broad screen; it does not justify
a long training run. The earlier 432-shot v5 screen remains failed on two of
its eight original gates.

Offline checks:

```sh
uv run python -m unittest tests.test_diverse_v5_seeded_screen -q
uv run python diverse_collection_v5_seeded_screen.py plan
```

The plan command creates no cloud resource. A future paid run must reconcile
the live Trajectory wallet, pending bills, and protected reserves first.
`diagnose`, `upload`, and `submit` each require a wallet amount, the UTC time
it was read, and the total protected reserve, all from that reconciliation:

```sh
uv run python diverse_collection_v5_seeded_screen.py diagnose \
  --wallet-credits AMOUNT --wallet-at-utc YYYY-MM-DDTHH:MM:SSZ \
  --protected-credits AMOUNT
uv run python diverse_collection_v5_seeded_screen.py diagnostic-report
uv run python diverse_collection_v5_seeded_screen.py upload \
  --wallet-credits AMOUNT --wallet-at-utc YYYY-MM-DDTHH:MM:SSZ \
  --protected-credits AMOUNT
uv run python diverse_collection_v5_seeded_screen.py submit \
  --wallet-credits AMOUNT --wallet-at-utc YYYY-MM-DDTHH:MM:SSZ \
  --protected-credits AMOUNT
uv run python diverse_collection_v5_seeded_screen.py status
uv run python diverse_collection_v5_seeded_screen.py report
```

The wallet quote must be at most 15 minutes old. The code enforces at least
409.3128 credits of other non-evaluation holds, including the 150-credit
margin, plus 66 credits for the next game gate, 31 credits for GPT/Claude,
and the earlier 432-shot v5 screen's separate unsettled two-credit allowance.
Until the first 200-game gate has a complete report and two stable posted-bill
snapshots, its full 69-credit cap is also held: the required protected amount
is **577.3128** credits. Once reconciled, the posted bill is already reflected
in the fresh wallet, so the code holds a one-credit late-charge tail instead,
making the required protected amount **509.3128** credits. The new mini-screen's
two-credit cap is additional. A caller cannot lower those minimums with
`--protected-credits`. The earlier screen's hold can be released only after
its bill is independently reconciled.

Trajectory does not enforce a provider-side credit stop. The report command requires all 32
native `ENV_DONE` rewards, re-renders each exact prompt and seed, independently
replays the physical grade and winner, verifies every full parsed action, and
then applies the frozen gates. No model promotion occurs in this workflow.
