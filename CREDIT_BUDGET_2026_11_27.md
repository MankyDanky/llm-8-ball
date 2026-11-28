# sf-hackathon 8-ball training budget, 2026-11-27

The user reported **542.04 credits remaining** for `sf-hackathon` immediately
before the v4 pilot submission (recorded at 00:56:55 UTC). This is the wallet
anchor. The Trajectory SDK's posted run-cost ledger was **490.728668 credits**
across 286 records at the 01:01 UTC read; it is a separate accounting view and
must **not** be subtracted from the wallet again. The ledger does not expose
wallet balance or reliable charge-posting timestamps.

## Committed or protected amounts

| Item | Credits | Treatment |
| --- | ---: | --- |
| Unsettled SFT allowance | 89.0928 | Retain until the cancelled batch-four attempt has a final bill or a defensible smaller exposure. |
| Independent game evaluations | 100 | Protect candidate vs step49, GPT, and Claude on fresh paired racks. |
| Unspent margin | 150 | Protect against delayed charges and cost variance. |
| Earlier direct prompt smoke | 0.22 | Retain until direct deployment charges are reconciled. |
| Submitted v4 10-step pilot | 70 | Planning ceiling, **not** a provider-enforced dollar or rollout cap. |
| Longer training envelope | 100 | Shared by the submitted 20-step v4 continuation and any later finite stages; no simultaneous v5 long run. |
| **Total held** | **509.3128** | |
| **Uncommitted against wallet anchor** | **32.7272** | |

A separate **2-credit v5 native screen allowance** was taken from the
32.7272 uncommitted credits, leaving **30.7272** against the original wallet
anchor before subsequent posted charges. The [432-shot v5 screen](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_f95ef5f75a194702a97160de6a1ce7cc/trajectories)
was submitted after eight native diagnostics and an exact ready-spec audit.
Its fourfold padded projection was 1.667269 credits including diagnostics.
The screen completed 432/432 native rollouts with zero failures; its strict
physical report failed two of eight frozen training-signal gates, so no v5
long run was submitted. The latest posted sample and diagnostic charges total
**0.1383141747 credits**, subject to settlement. The two-credit planning
allowance remains protected until the bill is reconciled. This allowance has
no provider dollar auto-stop.

The [20-step v4 continuation](https://platform.trajectory.ai/sf-hackathon/models/trn_9ed4c854167c4ebfa5bcb15b7c52bcfd)
was submitted from the optimizer-updated pilot step-10 checkpoint. The pilot's
later posted bill was 0.6554915732 credits. A threefold price pad on that
observed unit, 3,840 allowed training attempts, 48 validation attempts, and
10 optimizer credits project **38.6354 credits**, below its **50-credit
experimental stage allowance** inside the existing 100-credit longer-training
hold. This is a planning allowance, not a provider-enforced stop. The 24
unique v4 training states make independent full-game transfer mandatory before
promotion or additional training spend. The broad v5 screen later failed its
predeclared signal gate; its ordinary-state samples repeatedly chose identical
actions.

The [200-game candidate match](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_6a41743ee0dc44d8aa681387f70225f5/trajectories)
was also submitted within the separate 100-credit evaluation hold. Its padded
projection is 54.8372 credits against a 55-credit stage allowance; the
completed 16-game development match posted 0.1104563 credits and was tied
8–8. Both submissions used the exact user-reported 542.04-credit wallet
snapshot from 00:56:55 UTC, plus a two-hour protected-snapshot exception that
required all held credits, the separate two-credit screen, a 15-credit drift
allowance, and posted-ledger growth below that drift allowance. The snapshot
is not a current provider wallet reading; the ledger is not subtracted from
the wallet again.

The earlier 509.3128-credit conservative hold total is preserved by replacing
100 credits of completed-phase allowances with the 100-credit conditional v5
envelope. The retired allowances are the completed prompt comparison (60),
superseded v3 diagnostics/upload (12), corrected v3 diagnostics/upload/sample
(14), and v4 diagnostics/upload/sample (9 + 3 + 2). The v4 sample's latest
posted bill was 0.0910481629 credits and the four v4 diagnostic bills totaled
0.0030956383. All associated evaluations are terminal. Delayed bill changes
remain covered by the margin and unsettled SFT hold. This envelope does not
authorize simultaneous 100-credit stages or promise that all 100 will be spent.

The v4 pilot's 10 optimizer steps, batch 2, group 8, and 16 concurrent
trajectories imply 160 nominal train samples. The guarded planning scenario
allows 3,200 train attempts, 64 validation attempts, a threefold per-shot price
pad, and 10 optimizer credits, projecting **19.276078288 credits** versus its
70-credit hold. Trajectory offers no enforced dollar/rollout stop on this run;
the finite 10-step configuration limits updates, while flat groups can increase
attempts. The cloud run continues if the laptop closes.

The pilot succeeded with 10/10 steps and 267/267 completed trajectories. Its
later posted charge is **0.6554915732 credits**, subject to final settlement.
The 70-credit hold remains in this table until the provider bill is defensibly
final; the posted amount alone is not a fresh wallet quote and is not
subtracted from the 542.04 wallet again.

The bounded 20-step continuation and the pilot's 200-game full-game gate have
both completed. The continuation is experimental: its 24 distinct train states
and held-out shot rewards cannot establish better play. The pilot's frozen
200-game gate tested both seats and opening cohorts on fresh racks and passed
its predeclared v14 same-protocol gate: **116–84**, with paired-rack 95% interval
**[0.51, 0.65]**, seat scores 0.60/0.56, cohort scores 0.60/0.56, zero
candidate invalid endings versus one fixed, lower candidate foul rate
(0.118012 versus 0.128522), and no draws. The [strict report](hybrid_checkpoint_gate_v14_confirm_report.json)
has SHA-256 `a54f0c984f6987b95855b4351dfffa38e01048e31ce447dcebb4fc1f36c3c098`.
Both match players used `prompt-v14` with a 1,024 output-token cap per
shot. The candidate has not been deployed to the playable game, which still
uses step 49 on `league-v4` with a 4,096-token cap. An exact-live-protocol
comparison is still needed before replacement. A continuation checkpoint needs
its own independent full-game gate before promotion and same-setting GPT/Claude
comparisons. Reconcile the first
gate's posted bill and a fresh wallet balance before reserving another paid
200-game gate: the v14 and v16 55-credit confirmation stages, the separate
66-credit exact-live gate, and the 31-credit external match exceed the old
100-credit independent-evaluation hold unless the first cap's unused portion
is released after stable billing.

At the 02:28 UTC check, the continuation succeeded at 20/20 steps with 531/531
completed training trajectories, no failures, and a latest posted bill of
**1.069059425 credits**, which may still rise. Held-out means for the same
eight tasks were 0.616018 at step 0, 0.6136055 at step 10, and 0.5090445 at
step 20; the predeclared rule selected step 10 locally. This is not evidence
of better full-game play. The first 200-game pilot gate reached 200/200 native
scored games, zero failures and a provider mean of 0.58. Its strict replay
passed as recorded above. At **02:50:22 UTC**, its posted bill was
**1.2051223135 credits**; settlement may raise that amount. The organization
posted ledger then totaled **494.1857396432 credits**, a separate view that
must not be subtracted from the user-reported wallet balance again.

The offline seeded broad-state mini-screen has its **own two-credit planning
cap**, separate from the previous 432-shot v5 screen's protected two credits.
The v16 continuation-game and v15 GPT/Claude paid preflights conservatively
reserve both screen allowances until separate reconciliation. They now also
reserve **66 credits** for a separate, exact-live-protocol pilot comparison:
the completed v14 gate used a different step-49 prompt and output limit from
the playable server, so its 116–84 result cannot justify replacing that bot.
The v16 planning floor before pilot-bill release is **577.3128 credits**.
The current v15/trial preflight also retains the unspent v14 stage cap, and
therefore holds **643.9972214 credits** at the 02:56:58 UTC posted ledger.
The completed v4 pilot's old 70-credit training hold can be reduced
to a one-credit delayed pilot tail only after its terminal run and posted bill
and the v14 gate bills stay unchanged across two observations at least 30
minutes apart. After that release the floor is **508.3128 credits**, retaining
the original 150-credit margin, the separate pilot and first-gate one-credit
tails, the v16 66-credit gate, the v15 31-credit comparison, the exact-live
66-credit gate, and both two-credit v5 screens. The first pinned observation
was recorded at **02:56:58 UTC** on 2026-11-27; a matching second observation
cannot count before **03:26:59 UTC**. The 542.04 quote from 00:56:55 UTC is
stale; every paid preflight needs a fresh provider wallet quote that reflects
the posted pilot and gate charges. No seeded mini-screen, v16 game test,
exact-live game test, or new GPT/Claude match has been submitted.

## Reconciliation and new submissions at 03:34 UTC

At approximately **03:25 UTC**, the user reported a new `sf-hackathon` wallet
balance of **536.38 credits**. A second provider read at **03:27:15 UTC** matched
the first 02:56:58 read: pilot bill **0.6554915731583333**, v14 development
**0.11045628636666667**, v14 confirmation **1.205122313533333** and four
diagnostics at zero. The reconciled forward floor is **508.3128 credits**,
leaving **28.0672 credits** of headroom at the user quote, including the
unchanged 150-credit margin and all listed stage holds. The quote preceded the
second unchanged bill read by about two minutes and passes the existing v16/v17
15-minute freshness check; it must not be relabeled as a later quote.

The four v17 exact-live diagnostics were then submitted and physically audited.
The 16-game development spec was uploaded as
`bm_f5a129629a05405889012683551a82ba` and its evaluation was submitted as
`evr_daa1acc649934cd69f9ece2e86fbdc35`. The 200-game confirmation, v18
signal screen, and v18 training remain unsubmitted. A full 1,608-shot v18
screen requires a five-credit planning hold; the existing two-credit small
screen cannot cover its threefold padded 4.56983-credit estimate.

## V18 collection reserves at 03:46 UTC

Reserve **4 credits** for up to two 120-state, two-response mining passes
(2 credits per protocol), and **5 credits** for the 201-state, eight-response
decisive fixed-prompt screen. These are additional forward holds, not posted
charges or provider-enforced stops. Both remain reserved concurrently with
all earlier holds, including the **150-credit unspent margin**. The combined
forward floor is **517.3128 credits**. At the 03:25 UTC wallet quote of
536.38 credits, this left **19.0672 credits** of planning headroom. The mining pass supplies hard-state
nominations; the decisive screen must still pass its fixed-prompt signal and
reward-alignment gates before a longer training submission.

## Bounded 03:25 wallet snapshot and live submissions

The user-reported **536.38-credit** wallet is pinned to
`2026-11-27T03:25:20Z`. After its 15-minute fresh window, a paid preflight may
use that exact quote for up to two hours only while the live posted ledger
remains within **15 credits** of the pre-quote **494.1857396432-credit**
baseline. This baseline predates the quote, so the drift check is
conservative. The quote covers the full **517.3128-credit** forward floor
*plus* the 15-credit drift allowance, leaving 4.0672 credits above both.
The already protected 150-credit unspent margin is untouched. A later quote
or a larger ledger increase requires a new budget check. This is a planning
guard, not a provider-enforced spending stop; the old quote is labeled
`bounded_snapshot` in receipts and never represented as fresh.

The v17 200-game confirmation spec is
`bm_2c41df64e1bf4baabbb1ab531a5df75b`; the [evaluation](https://platform.trajectory.ai/sf-hackathon/evaluate/runs/evr_bb76db0c9c2e4ae0b37bd3299d0cfc10/trajectories)
is `evr_bb76db0c9c2e4ae0b37bd3299d0cfc10`. Its padded estimate is
54.83722584 credits within the existing 55-credit confirmation stage hold;
the 16-game development charge has since posted at 0.1244307569 credits.
No result from the 200 games has been interpreted yet. The first v18 mining
diagnostic, `bmd_dca64b5792cc48ea91efd5b0f3ae9580`, failed with a cloud
package mismatch (`Game.bot_user_prompt` missing), so no 240-shot mining
evaluation has been submitted. Its failure is being repaired with a new
runtime identity and a new diagnostic receipt.
