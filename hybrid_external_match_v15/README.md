# Frozen direct GPT/Claude match plan

This offline package compares a pinned Qwen checkpoint with the playable
step-49 reference against GPT and Claude. Each arm plays the same 12 fresh
physical tables twice, swapping seats: six post-break and six varied-break
tables. Both policies receive the exact v14 observation, system prompt, and
full v3 shot controls. The native result is the guarded playable game's
winner, audited by replaying every recorded move through the same physics.

The four 24-game evaluations contain 96 games total. Per opponent, the report
shows Qwen's score for each arm and a paired, rack-resampled 95% interval for
candidate minus step-49 score. This small match can reveal a clear regression
or promising gain under these frozen openings. Its interval will often be
wide; it cannot establish general superiority over GPT or Claude, and does
not replace the independent 200-game Qwen-versus-step-49 promotion gate.

`hybrid_external_match_v15_run.py plan` and `status` are local-only commands.
The remaining commands access Trajectory and require an explicit candidate
deployment, a recently checked wallet balance and timestamp, a completed
billed v14 pilot confirmation, a posted pilot bill, and posted reference game
bills. For the 20-step v4 continuation, pass its selected optimizer checkpoint
and test deployment with `--candidate-kind v4`; the training run ID is pinned
to `trn_9ed4c854167c4ebfa5bcb15b7c52bcfd`. The launcher checks its pilot
step-10 parent, completed 20-step training run, selected optimizer checkpoint,
all three held-out validation rounds, and exact deployment weights. For an
eventual v5 candidate, pass its checkpoint, deployment, and training run IDs
with `--candidate-kind v5`. The launcher pins each comparison's identities in
one state file and refuses a later silent substitution.

Paid v5 comparisons currently fail closed because no independent, physically
replayed same-candidate full-game promotion receipt is wired for v5.

The billed v14 confirmation above audits the **pilot** checkpoint. It does not
establish that a later v4 continuation checkpoint improved. Before any paid
v4 GPT/Claude command, the launcher requires the separate v16 confirmation
report for the exact step-10 or step-20 optimizer checkpoint it selected. It
checks the saved report hash,
200 native games on fresh racks, the predeclared promotion pass, posted bill,
and replays the cloud trajectories through the guarded physics again. The
GPT/Claude match is an additional small external-opponent comparison.

The 31-credit planning hold is split into 21 for four evaluations, 2 for eight
native diagnostics, 2 for spec uploads, 2 for deployment inference, and 4 of
margin. Historical minimal-reasoning full-game bills give a threefold padded
projection of about 19.99 credits for the evaluations. Every paid step checks
the current posted bill and a fresh wallet quote. Trajectory does not provide
a provider-enforced dollar stop, so this remains a bounded plan rather than a
guaranteed maximum bill. Fresh-wallet preflight also protects the 150-credit
margin, separate two-credit holds for the earlier 432-shot v5 screen and the
seeded mini-screen, the remaining v14/v16 game-gate capacity, and 66 credits
for a separate comparison using the exact live step-49 prompt and output
limit. The completed v4 pilot's old 70-credit training allowance and v14
game-gate capacity can fall to separate one-credit delayed-charge tails only
after two matching observations of the terminal pilot and gate bills at least
30 minutes apart. A later bill change restores both holds. The fresh wallet
must also reflect those posted charges against the prior 542.04-credit anchor.
Both screen holds remain until independently reconciled. The v16 and exact-live
gates are outside this match's 31-credit hold. Posted charges are already
reflected in the wallet and are not subtracted again. No cloud resource was
created while staging this package.

Local contract checks:

```sh
uv run python -m unittest tests.test_hybrid_external_match_v15_run -v
uv run python hybrid_external_match_v15_run.py plan
```
