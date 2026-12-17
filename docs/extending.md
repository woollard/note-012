# Extending the experiment (workflow I)

The frozen files are the record of n12b-v1: keep them unchanged, and put new work in new files and new output
directories. A changed frozen file makes `analysis/verify_integrity.py` fail, and the frozen runner refuses to start.

**New analyses of the existing readouts.** `analysis/rescore.py` writes `scored_rows.csv`, one row per item × P,
with every frozen outcome and the probability-weighted versions. Load the 40-way distributions directly from
`raw_c1.jsonl` and `raw_c2.jsonl` (see `docs/data.md`). `analysis/common.py` has helpers for the selected answer
(the frozen scorer) and chain offsets. Label analyses that were not pre-registered as post hoc, as
`tools/explore_n12b.py` does.

**Alternative scoring rules.** Write a new scorer next to `src/n12b/score.py` rather than editing it, and feed
its rows to `n12b.stats.primary_analysis`. `analysis/rescore.py --progress strict` shows the pattern.

**New stimuli.** `src/n12b/stimuli.py` builds every condition from a family (`n12.generate.make_family`).
Use a new namespace, so that no family, item id or random stream collides with `n12b-v1`, and write the output to
a new file. Length-matched IRREL prefixes and `n_tokens` need the pinned tokenizer. Validate new stimuli
independently, as `tools/validate_n12b_stimuli.py` does (with `N12B_STIMULI=<file>`).

**New model runs.** The frozen runner reads only the frozen stimuli and refuses a modified manifest, so new
designs need their own runner, manifest and freeze. `src/n12b/shared_forward.py` documents the derivation the
multi-exit readout depends on (transformers 5.24.0). Any other version or model needs its own validation gate
against independent full forwards, as C0 does here, before any readout is interpreted.
