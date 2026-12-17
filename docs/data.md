# Data formats

All files are UTF-8 JSON or JSON Lines. Paths are relative to the repository root.

## Stimuli: `n12b/n12b_stimuli.json` (frozen)

Top level: `namespace` (`n12b-v1`), `val_namespace`, `effort` (`low`), `n_families` (128), `supplement`
(256 families; cells FULL r=0 and r=2), `k_levels` ([4, 8]), `window` (3), `main` (3,584 C1 items),
`self` (723 C2 items), `val` (84 C0 items), and `sha256`. `sha256` is the sha256 of
`json.dumps(<all other keys>, sort_keys=True)`; the manifest records it as `design.stimuli_sha256`.

Each item:

| Field | Meaning |
|---|---|
| `item_id` | `<family>-k<k>-<CONDITION>-r<r>`. C2: `<pilot item>-srcP<P>-<cut>` |
| `family_id`, `k`, `condition`, `r`, `j` | family; hops required; prefix condition; hops remaining; steps supplied (`r = k - j`) |
| `thinking` | the supplied reasoning prefix (C1 only; C2 prefixes are inside `prompt`) |
| `prompt` | the exact text that was tokenized, ending in `ANSWER: Box` |
| `prompt_sha256` | sha256 of `prompt` |
| `n_tokens` | prompt length in tokens (pinned tokenizer) |
| `candidate_first_ids` | the 40 candidate names and the token id of each name's first token |
| `oracle.chain_window` | s_0 ... s_{k+3}; `oracle.target` = s_k |
| `oracle.progress_origin_index` | j, the index of the supplied state |
| `oracle.supplied_state` | s_j (WRONG: the decoy d_0) |
| `oracle.decoy_chain`, `oracle.decoy_target` | WRONG only: d_0 ... d_{r+3}, disjoint from the window |
| `supplement` | true for the 256 supplement families |
| C2 only: `source_item`, `source_P`, `cut`, `own_answer` | the pilot trace, the P that generated it, the cut (`j0`, `j1`, ..., `natural_end`) and the answer the model gave at the end of that trace |

The oracle fields are never rendered into the prompt.

## Readouts: `runs/n12b/run-20261125T153834Z/raw_c1.jsonl`, `raw_c2.jsonl`

One line per item, atomic: `{"item_id", "prompt_sha256", "session", "rows": [5 rows]}`. Each row:

| Field | Meaning |
|---|---|
| `P` | loop count, 1 to 5 |
| `first_logprobs` | log-probability of each of the 40 candidates' first token under the full-vocabulary softmax at the answer position (fp64 from fp32 logits). Renormalise over the 40 for candidate probabilities |
| `vocab_argmax` | full-vocabulary argmax token id |
| `structural_ok` | the shared forward made exactly 96 decoder-layer visits and returned all 5 exits |
| `n_tokens` | prompt length |
| `core_cos_prev`, `core_delta_norm`, `core_norm` | P ≥ 2: last-position core-state cosine with pass P−1, norm of the change, norm |
| `kl_prev_exit_fullvocab` | P ≥ 2: KL(exit P ‖ exit P−1) over the full vocabulary |

## Validation: `raw_c0.<session>.jsonl`

468 rows. `kind` is `shared_vs_direct` (84 items × P 1..5 = 420) or `direct_vs_direct` (determinism; 24 items × P 3, 5
= 48). Fields: `max_abs_logit`, `max_abs_norm_logprob`, `tv`, `argmax_equal`, `direct_margin`, `bitwise_equal`,
`ok`. `raw_c0_archived_diag.<session>.jsonl` (360 rows) compares with archived pilot no-CoT readouts; it is a
diagnostic and not a gate.

## Run summary and analyses

- `results.json`: the runner's record: integrity check, versions, S0/S0b/S1 stages, C0 summary, per-block
  timings, the P-switch verification log.
- `ANALYSIS.json`: output of `tools/analyze_n12b.py` (gates, primary, secondary, claim map).
- `runs/n12b/exploratory/`: output of `tools/explore_n12b.py` and its written report (post hoc).
- `runs/n12b/RESULTS-MANIFEST.json`: sha256 of every execution file, the session id and the freeze commit.

## Pilot inputs: `pilot/pilot_stimuli.json`, `runs/pilot/pilot-v1-run1/raw_cot.jsonl`

The 48 pilot chain-of-thought items and the 96 traces the model generated for them (P = 1, 3, 5), from which
the C2 prefixes are cut. Fields of a trace: `item_id`, `P`, `seed`, `n_generated`, `hit_cap`, `raw`
(the generated text with its special tokens).

## Name pool: `data/namepool-v1.json`

41,834 invented five-letter names with their token ids and token strings under the pinned tokenizer.
