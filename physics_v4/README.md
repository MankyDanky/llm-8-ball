# Expanded 8-ball training states

This spec keeps the v3 prompt, full shot controls, parser, Pooltool simulation,
and reward exactly as implemented in `physics_v3`. Its 300 test states are copied
byte-for-byte from v3. It retains the original 2,400 train states and adds 9,600
more reachable positions from the same seeded full-game generator. Train and test
rack seeds use disjoint even and odd namespaces.

Generate and audit locally:

```sh
.venv/bin/python -m physics_v4.tasks generate
.venv/bin/python -m physics_v4.validate
```

The uploader records the content-addressed spec ID in
`.trajectory-physics-v4-state.json` under `specs`. The task loader uses
`tasks.index.json` for direct byte-offset access, so cloud rollouts do not scan
the full JSONL file.

After local audit, publish and check one managed task before a full baseline:

```sh
.venv/bin/python physics_v4_run.py diagnose --model 27b --task-id 1 --split test
.venv/bin/python physics_v4_run.py upload
.venv/bin/python physics_v4_run.py baseline --model 27b
```

Training from the base model uses `train --model 27b --steps N`. To start v4
training from a completed v3 run of the same Qwen model, use
`train --model 27b --steps N --resume-from trn_... --weights-only`; the weights
carry over while the optimizer and dataset position start fresh. The SDK accepts
`parent_checkpoint_id` with `load_weights_only`; the platform still validates a
particular cross-spec launch when submitted. To use an already evaluated checkpoint
from a pilot that is still running, pass
`--parent-checkpoint-id CHECKPOINT_ID --weights-only` instead of `--resume-from`.
The launcher checks that this is a committed, deployable checkpoint of the requested
base model and project. It finds runs recorded in local v2/v3/v4 state files; add
`--checkpoint-run-id TRAINING_RUN_ID` to verify an otherwise unknown run.
