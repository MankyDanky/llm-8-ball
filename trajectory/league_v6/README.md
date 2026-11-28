# Mixed-opponent full-game curriculum (offline candidate)

This version keeps the current playable shot prompt, action parser, Pooltool
physics, 8-ball rules, game reward, and the verified `league_v4` opening states.
Each of 500 training openings is played from both learner seats against the
same opponent. A fixed-seed shuffle assigns exactly 250 openings to the
deployed step-49 bot, 125 to the deployed step-150 bot, and 125 to a 24-shot
physics search policy. The 40 held-out openings are disjoint from training and
always use the step-49 bot, allowing a fixed-opponent 80-game gate. The two
frozen deployment IDs are explicit in the manifest; the API key is a
`SecretRef`, never a task argument or a source file.

The runtime entrypoint delegates to `league_v4.harness.run`. This isolates the
curriculum change to opponent selection. The staged source includes the current
playable `physics_v3.prompt` and `play.server`; run a same-spec baseline before
attributing any match change to training. Mixed-opponent train tasks need
managed diagnostics for each of the three opponent kinds and both learner
seats. Held-out diagnostics need both seats. Also verify the physics opponent
does not error on blocked tables before scaling.

Build and inspect the manifest locally without creating cloud resources:

```sh
uv run python -m unittest tests.test_league_v6_spec -v
uv run python - <<'PY'
from collections import Counter
from league_v6.spec import build_spec, opponent_for_episode
from league_v6.packaging import stage_runtime
from tempfile import TemporaryDirectory

spec = build_spec()
print(spec.name, len(spec.tasks))
print(Counter(opponent_for_episode(i, "train") for i in range(0, 1000, 2)))
with TemporaryDirectory() as directory:
    print("Staged:", stage_runtime(directory))
PY
```

This candidate has not been uploaded or trained. Inference remains a direct
mapping to the current browser game, with the same full shot controls.
