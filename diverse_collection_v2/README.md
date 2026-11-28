# Dense tactical reward calibration

This is an **offline reward prototype**, not a submitted Trajectory spec or a
trained checkpoint. It preserves the full v3 shot action: free angle, power,
side/top spin, elevation, cue placement when legal, and pot or safety intent.
The actor receives the ordinary league-v4 observation. Scenario labels and
private witnesses are used only by grading and this local audit.

The existing rare-shot collector pays nearly constant low rewards for most
misses. That can leave a group-based RL update with no within-state reward
variation. `reward.py` instead replays every valid shot through the guarded
playable `Game.play` and scores its physical successor:

- **Position:** a legal retained called pot earns credit for actual next-shot
  direct-pot access. Side spin earns an additional amount only when it improves
  that access over the same action with zero side spin.
- **Safety:** a clean turnover earns credit when the opponent's next legal
  direct-pot opportunity falls. A called pot still has a separate offensive
  score.
- **Break:** legal physical spread and pocketing use the prior collector's
  guarded break signal. Invalid shots, fouls, and losses earn zero.

The [offline audit](offline_signal_report.json) replays all 16 selected safety
and 16 selected side-spin position witnesses, plus one fixed counterfactual
for each. On the position tables, the spun shot kept the called pot and scored
above its identical zero-side-spin action in **16/16** states, with mean reward
0.715781 versus 0.560876. For safety, the witness scored above an angle+12°
counterfactual in **10/16** states; six counterfactuals made a stronger clean
defense, so the reward does not blindly prefer the witness. Mean scores were
0.670429 versus 0.366912. All results use the actual guarded simulator and
frozen reachable tables. Three physical tests pass.

These are selected tables and scripted actions. They show that the score
responds to relevant physical differences nearby. A separate [full-game
alignment audit](game_alignment_audit.py) played both candidate successors to
completion with the same guarded game and a frozen search policy. With eight
search simulations per subsequent shot, the dense reward agreed with the
eventual winner in 10 of 14 pairs with different winners. With 24 simulations,
it agreed in only **7 of 16** such pairs and disagreed in nine. The other 16
pairs had the same winner. The [stronger-policy report](game_alignment_search24_report.json)
is material negative evidence: this reward is **not approved for cloud training**.
It can prefer attractive one-shot geometry that does not improve the full game.

The same search24 full-game outcomes also exposed a limitation in the sparse
v1 skill collector: its reward ordering agreed with the eventual winner in
7 of the 16 pairs with different winners, and disagreed in nine
([comparison](v1_reward_search24_alignment.json)). V1 is useful as a
**rare-skill yield diagnostic**, not as proof of full-game improvement. No
rare-shot proxy here is approved for a long optimizer run.

The next paid step, if the remaining credit reserve permits it, is a bounded
native model-sample diagnostic on distinct train/test states, or another reward
that clears a stronger alignment gate. Audit every action and reward against
physical replay, and
quantify within-state variance and actual effective safeties and beneficial
side-spin shots before any optimizer run. Keep the current step-49 checkpoint
and its v4 prompt until a fresh paired full-game gate demonstrates a gain
without a legality regression.

```sh
uv run python -m diverse_collection_v2.offline_audit
uv run python -m diverse_collection_v2.game_alignment_audit
uv run python -m diverse_collection_v2.game_alignment_audit --search-simulations 24 \
  --output diverse_collection_v2/game_alignment_search24_report.json
uv run python -m unittest tests.test_diverse_collection_v2 -v
```
