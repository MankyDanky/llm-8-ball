# Broad full-game shot curriculum (offline candidate)

V5 is a scalable post-break and full-play tactical Trajectory spec. The actor
returns exactly one shot with the same playable v3 controls as the browser:
continuous aim angle, power, side spin, top/draw spin, elevation, any legal cue
placement when ball in hand, a called ball and pocket for pots, or safety
intent. The `physics_v3.schema.parse_shot` contract and guarded `Game.play`
transition enforce legal ranges, pockets, groups, fouls, turns and wins. The
prompt uses the public `prompt_v14.observation` and gives optional physically
checked examples without limiting the actor's action choices.

The frozen selection has 6,000 unique v6 training tables: 400 from each of
15 reachable strata covering open tables, solids, stripes, legal eight-ball
endgames, last one/two group balls, ball in hand, hard cuts, no clear direct
pot, and breaks. It also includes all 36 v1 training tables, among them 24
witness-backed post-break safety and side-spin-position states. The default
spec gives those 24 rare states eight independent sampling slots each, for
6,204 train tasks but 6,036 unique train states. There are 2,354 distinct
train rack seeds. The default test sample is 20 per v6 stratum plus all 12 v1
test states: 312 tasks from 53 rack seeds. Set `test_per_scenario=None` to
include all 1,212 unique held-out states from 153 rack seeds. Hold-out shot
intervals are correlated within racks, so resample whole rack seeds for
uncertainty; independent full-game matches remain the playing-strength gate.

`selection.json` pins the source IDs, original splits, rack seeds, rule-state
fingerprints and source file digests. Generation audited zero train/test
overlap in rack seeds, rule states and physical table geometries. Staging
rederives that selection from the frozen source files and excludes private v1
selection witnesses. The witness actions never enter the actor's image or
prompt.

The native reward is the corrected full-game hybrid: invalid actions and
actual first-shot fouls score zero; a clean first shot scores 90% eventual
winner after a deterministic 24-simulation search player continues both
seats, plus 10% tactical quality from the physical successor. The tactical
part applies to legal break spread, called-pot position and direct-pot access,
positive side-spin position gain against an identical zero-spin shot, or a
clean defensive leave. A physical defensive leave may arise without the
model declaring safety intent; the logged `intent` and `declared_safety`
distinguish those cases. Solver errors and games exceeding 40 follow-up
shots raise ungraded errors. The fixed continuation is an approximation,
which is why promotion requires independent complete games against the
reference bot and GPT/Claude opponents.

Build a small screen with stable source task names under a distinct spec name:

```python
from diverse_collection_v5.spec import build_spec

screen = build_spec(train_per_scenario=2, test_per_scenario=2,
                    rare_train_repeats=1)  # 66 train, 42 test
full = build_spec()                          # 6204 train, 312 test
all_test = build_spec(test_per_scenario=None) # 6204 train, 1212 test
```

The uploader can stage a self-contained Docker context with
`diverse_collection_v5.packaging.stage_runtime(destination)`. This local
candidate has not itself been uploaded, evaluated natively, or trained.
Before spending credits on a long run, run a native screen over each stratum
and inspect sampled action validity, real first-shot fouls, winner variation,
continuation failures and reward variation within each state.

Local checks:

```sh
uv run python -m unittest tests.test_diverse_v5 -v
```
