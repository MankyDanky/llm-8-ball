# V18 exact-prompt group signal screen (offline staging)

This package stages one unrestricted physical 8-ball shot per public source
state. The model receives the same `Game.bot_user_prompt()` and v3 system
prompt as the playable browser bot. Choose one protocol explicitly:
`pilot-v14-4096` or `step49-league-v4-4096`. The v17 game gate must choose
which protocol and checkpoint to use before any paid screen. There is no extra
presentation seed. Each Trajectory `TaskSpec` is one fixed state and prompt;
`val_trajectories_per_task=8` requests eight native samples of that *same*
task at temperature 1. The full screen is 201 prompt groups × 8 = 1,608
shots. The reduced exploratory screen is 80 × 8 = 640 shots.

The full provisional manifest includes 15 v6 strata with five hard train,
two uniform train anchor, and four development tables per stratum, plus
24 v1 rare train and all 12 v1 development tables. The v1 development set
contains four break tables as well as safety and position tables. Every table
has a unique rack seed and physical geometry across the screen; train and
development racks are disjoint. The manifest SHA-256 is pinned in
`manifest.py`, and the staged runtime has a reproducible content digest.

**Hard-table nominations are provisional.** The 75 current hard labels are
deterministic public-source placeholders. The separate 240-response mining
pass must select five of eight candidates in each stratum using only its
train split. Reseal this manifest and update its SHA after those nominations.
The 60 v6 and 12 v1 development tables must stay untouched by selection.
The current offline plan explicitly reports this pending gate and no paid
submission command exists. The 640-shot fallback cannot authorize longer RL.

The scorer replays one actor shot through guarded `Game.play` and uses the v5
0.90 terminal outcome plus 0.10 physical tactical score. The offline report
replays every native reward and requires `ENV_DONE`, one system/user/assistant
exchange, the exact fixed prompt, one matching reward component, and eight
distinct trajectory IDs per task. It computes clean action, reward, and winner
variation **within each fixed prompt group**. It rejects mixed prompt hashes.
The report keeps long training unauthorized until mining, v17 protocol choice,
reward alignment, and independent game gates are complete.

## Offline commands

```sh
uv run python -m unittest tests.test_diverse_v18_signal -q
uv run python diverse_collection_v18_signal_screen.py plan \
  --mode full1608 --profile pilot-v14-4096
uv run python diverse_collection_v18_signal_screen.py plan \
  --mode fallback640 --profile step49-league-v4-4096
```

The `plan` command stages an image in a temporary local directory, checks its
content digest and task tags, and enforces a hard *planning* preflight. It
uses the largest observed diagnostic unit, a 3× price pad, four native
diagnostics for the full screen, and a 0.10-credit setup margin:
4.681200429 credits within a separate five-credit hold for the
full plan, or 1.91883888 within the existing two-credit exploratory hold for
the fallback. Trajectory does not provide a provider-side dollar stop. A
fresh wallet quote and budget-ledger amendment are still required before any
cloud submission.

Once a separately authorized evaluation exists, export **normalized native
JSONL** records, one per completed trajectory. Each line needs:

```json
{
  "trajectory_id": "provider trajectory ID",
  "task_name": "exact TaskSpec label",
  "task": {"mode": "full1608", "profile": "pilot-v14-4096", "split": "train", "source": "v6", "source_task_id": 123},
  "status": "completed",
  "termination_reason": "ENV_DONE",
  "messages": [
    {"role": "system", "content": "exact system text"},
    {"role": "user", "content": "exact live observation"},
    {"role": "assistant", "content": "one JSON shot"}
  ],
  "reward_name": "v18_exact_live_fixed_prompt_hybrid",
  "reward_value": 0.0,
  "reward_explanation": "exact logged JSON explanation string"
}
```

The exporter must derive `task_name`, native status, step messages, and reward
from the provider's task/trajectory/reward records; do not synthesize them
from a local reply. A resumed ingest skips an identical trajectory ID and
rejects a changed one. It atomically saves each independently replayed row.

```sh
uv run python diverse_collection_v18_signal_screen.py ingest \
  --mode full1608 --profile pilot-v14-4096 --native-jsonl export.jsonl
uv run python diverse_collection_v18_signal_screen.py status \
  --mode full1608 --profile pilot-v14-4096
uv run python diverse_collection_v18_signal_screen.py report \
  --mode full1608 --profile pilot-v14-4096
```

The future paid submitter must pass `task_split="all"` explicitly because the
Trajectory evaluation default selects only test tasks. The native report
requires every planned trajectory, all 201 identities, and exactly eight
repeats per task. Its predeclared gates include ≥95% valid schema, ≥30% screened
train groups with distinct clean actions and reward spread ≥0.02, an
estimated ≥30% eligible fraction for the 474-state weighted curriculum,
winner variation in eight non-break strata, at least eight corresponding
development groups spread across at least four non-break development strata,
and physically useful defense and spin in both splits.

## Future guarded cloud submission

[`diverse_collection_v18_signal_paid.py`](../diverse_collection_v18_signal_paid.py)
contains a resumable `diagnose` → `diagnostic-report` → `upload` → `submit`
→ `status` → `report` path. **Do not run its paid commands yet.** It fails
closed while the hard nominations or v17 live protocol choice remain
provisional. After both are sealed, it still requires `--paid`, a wallet
quote from the past 15 minutes, two stable reconciled provider bill reads,
and a five-credit hold record in `v18_screen_budget_hold.json`. That record
must contain `{"screen":"v18-full1608","hold_credits":"5",
"ledger_sha256":"<current CREDIT_BUDGET_2026_11_27.md SHA-256>"}`. The ledger
must actually reserve the additional five credits; this file binds the paid
runner to that reviewed ledger version. The guard protects the previously
reconciled 508.3128-credit floor **plus** the separate four-credit mining hold
and the new five-credit screen hold: a **517.3128-credit** minimum wallet.

The submitter passes `task_split="all"` directly to `client.evals.create`.
It verifies the ready uploaded spec has 201 exact task labels, commands,
tags, and one runtime. Its strict report checks the provider selection is
`all`, the 1,608/1,608 native completion counts, exactly eight distinct
trajectories for **every** one of 201 task IDs, provider reward rosters,
and independent physical replay of each native step. It saves each verified
native record to local JSONL so the report can resume after interruption.
There is no automatic provider spending stop.
