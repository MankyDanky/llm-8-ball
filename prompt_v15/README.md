# Compact public-state prompt candidate (v15)

`prompt_v15.SYSTEM_PROMPT` and `prompt_v15.observation(game, shot_number)`
are local candidates. They are not wired into training, deployment, or the
playable server. The v3 JSON shot contract and physics are unchanged.

The observation keeps the current player, both groups and remaining counts,
phase and placement, legal targets, table/pocket geometry, all ball positions,
every v3 control, all 12 ranked direct-pot hints, and the same v14 checked
advice. It shows public ball coordinates at their source precision. Hint rows
include ghost-center inset and cut warnings; they remain optional geometry,
not proof of a pot. Break and regular foul rules match the current simulator,
including a rail after first contact, four distinct object-ball rails on the
break, a called 8, and exact cue-position bounds.

Offline parity checks: `uv run python -m unittest tests.test_prompt_v15 -q`
(4 passed). No managed model evaluation has been run, so shot quality and foul
rate under this candidate are unknown.

The reproducible token proxy is in `token_audit_qwen35_4b.json`. It used the
same cached Qwen3.5-4B tokenizer for both versions, counting system and user
message bodies joined by one newline (no chat template). On 75 heldout pilot
states without optional simulation advice: v14 88,822 tokens, v15 86,112,
a 2,710-token or 3.05% reduction (mean 36.13 tokens/state; range -46 to +67).
With full advice on heldout states 1, 9, and 13, savings were 65, 43, and
37 tokens. This proxy is not the exact Qwen3.6-35B tokenizer or a managed
billable-token count. Some states become longer because v15 includes exact
placement bounds, higher-precision coordinates, and explicit hint cautions.
