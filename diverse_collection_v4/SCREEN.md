# Native v4 post-break signal screen

`diverse_collection_v4_screen.py` pins a finite Trajectory screen to the
playable step-49 Qwen checkpoint. It has **no training command**. Its paid
commands require an explicit wallet quote, posted price references, exact
project/checkpoint/runtime identity, and distinct state receipts. The
user-reported 542.04-credit balance is an old anchor for this finite screen;
it cannot authorize an optimizer run. The anchor holds earlier v3 phase
allowances, v14 smoke allowance, other pending commitments, a separate
150-credit margin, and a future 70-credit pilot reserve. It leaves a
conservative 32.7272 credits uncommitted at that old balance. Provider-side
credit or rollout auto-stops are unavailable.

The 32 pinned source states comprise 12 safety and 12 position training
tables, plus four of each held-out test table. Source IDs retain their sparse
v1 values (`1,2,4,5,...`); they are never renumbered. Each state gets eight
independent temperature-1 actor replies from the same checkpoint, for 256
one-shot responses. The existing v3 reward plays every valid shot through
`Game.play` and follows clean shots to a terminal winner. The v14 prompt is
checked verbatim in each native trajectory.

Run the local plan and tests first:

```sh
uv run python -m unittest tests.test_diverse_collection_v4_spec tests.test_diverse_collection_v4_screen -v
uv run python diverse_collection_v4_screen.py plan
```

After checking the actual organization wallet, the four wiring diagnostics
can be submitted one at a time with `--case 0` through `--case 3`. The
following commands use the older user-reported anchor; replace it with a
fresh `--wallet-balance` and `--wallet-checked-at` when available. An old
anchor can block work conservatively if unrelated costs have since posted.

```sh
uv run python diverse_collection_v4_screen.py diagnose --case 0 --wallet-balance 542.04 --wallet-anchor
uv run python diverse_collection_v4_screen.py diagnose --case 1 --wallet-balance 542.04 --wallet-anchor
uv run python diverse_collection_v4_screen.py diagnose --case 2 --wallet-balance 542.04 --wallet-anchor
uv run python diverse_collection_v4_screen.py diagnose --case 3 --wallet-balance 542.04 --wallet-anchor
uv run python diverse_collection_v4_screen.py diagnostics-report
uv run python diverse_collection_v4_screen.py upload --wallet-balance 542.04 --wallet-anchor
uv run python diverse_collection_v4_screen.py submit-samples --bench-id <uploaded-v4-benchmark-id> --wallet-balance 542.04 --wallet-anchor
uv run python diverse_collection_v4_screen.py samples-report
```

Each diagnostic must finish as one native `ENV_DONE` response with the exact
v14 public prompt and matching provider reward explanation. An ambiguous
diagnostic submission is not retried automatically. The local plan checks the
SDK's 64-character tag limit before a diagnostic receipt is claimed. The
upload verifies all 32 tasks and a single ready runtime. The sample uses
`task_split="all"`, the exact step-49 checkpoint, and the measured diagnostic
bills. Its projected cost must fit the separate 2-credit sample allowance.
If v4 diagnostic bills have not posted, the launcher prices from the larger
of any posted v4 bills and the matching corrected v3 same-state bills, at
four times the weighted reference. The diagnostic preflight uses eight
times the older posted same-state bills and must fit the 9-credit allowance.
These are conservative estimates, not provider billing limits.

The report checks **all 256** trajectory endings, prompt messages, original
source hashes, provider reward components, eval reward rows, and run mean
against independent physical replay. It fails if any call is missing,
failed, truncated, or has a mismatched score. The predeclared signal gate
requires:

- At least 95% schema-valid replies.
- At least seven of 24 training states where *clean* shots have both a
  material hybrid reward spread of 0.02 or more and different terminal
  winners, including at least three of 12 safety and three of 12 position
  states. The old v13 native sample had six such states on these same tables.
- Physically effective clean defensive leaves in at least two training and
  one held-out safety states, regardless of the actor's declared intent.
- Retained called pots with physically useful side spin in at least two
  training and one held-out position states.

The report compares these counts descriptively with the pinned v13 native
screen. A passing v4 screen only justifies considering a **separate**, finite
optimizer pilot. That pilot needs a fresh provider wallet balance, posted
sample bill, a measured cost projection, and a same-prompt full-game
checkpoint comparison before any larger training run or browser promotion.
