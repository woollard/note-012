# Experiment Note 12 — One More Step: Behavioral Progress Without Task Completion in a Looped Transformer

Research artifact for **Experiment Note 12** (David M. Woollard, Standard AI, December 2026):
[labs.standard.ai/notes/Note-12.pdf](https://labs.standard.ai/notes/Note-12.pdf).

The note asks whether extra internal depth can stand in for explicit reasoning steps. It conditions a
variable-loop transformer on partly completed pointer-chasing computations, forces an answer, and reads that
answer out at five loop counts (P = 1 to 5). The model is **TML-d24-varloop-research** by Thinking Machines Lab.

The repository holds the frozen experiment exactly as it ran:
- the pointer-chasing generator and oracle;
- the prefix interventions and the forced-answer construction;
- the variable-loop instrumentation;
- the pre-registered scoring and statistics;
- the frozen protocol and manifest;
- all 4,391 frozen stimuli;
- every recorded readout: 21,535 item-depth observations, each a 40-candidate log-probability vector;
- the shared-forward validation records;
- the original pre-registered and post hoc analysis outputs.

It also adds offline tools that reproduce every value printed in the note. To run them:

```bash
python3 analysis/reproduce_note.py
```

The script ends with `ALL MATCH`. It needs no GPU, no model weights, no tokenizer, no network access and no
credentials. It uses only the Python standard library and runs in about 40 seconds (`--fast`: 2 seconds).

## Overview

| | |
|---|---|
| Model | `thinkingmachines/TML-d24-varloop-research`, revision `c90921bd5f78df6c8168173b9f8a3a850320c594` (Thinking Machines Lab, Apache-2.0). A variable-loop counterpart of Inkling 2 Mini: 24 decoder layers, of which the core layers 6–17 run P times. bf16 weights, eager attention, fp32 logits after the soft cap, batch 1, no cache |
| Task | 40 boxes; each box's card names another box (a random permutation). Start at a given box and follow the cards k times, with k ∈ {4, 8}. The model's thinking effort is set to low |
| Intervention | A reasoning prefix, written in the model's own step format ("Move i: A -> B."), is inserted into the model's thinking; the thinking is then closed and the answer is forced (`ANSWER: Box`). The prefix supplies j of the k steps, leaving r = k − j hops |
| Readout | The next-token distribution over the first tokens of the 40 candidate names, at P = 1, 2, 3, 4, 5. All five come from one **shared forward** with multi-exit readout |
| Outcomes | Exact-target accuracy (a = r), and normalized progress Q(a, r): the share of the remaining hops along which the selected answer lies on the oracle chain |
| Primary cell | Full correct prefix with r = 2: **384 families × 2 items** (k = 4 and k = 8) = 768 items |
| Contrasts | Accuracy and progress, P3 − P1 and P5 − P3. Family-level sign-flip tests and percentile bootstrap (10,000 each, fixed seeds), Holm over the four, equivalence margin ±0.10 (90% CI) |
| Scale | 3,584 controlled-prefix items (C1) and 723 model-generated-prefix items (C2), each read at 5 loop counts = **21,535 observations**. 84 validation items (C0) |
| Freeze | Protocol, stimuli, code and manifest frozen before execution (original tag `n12b-v1-manifest`, commit `3175466`, 2026-11-25) |
| Execution | One session on 2026-11-25, on one NVIDIA RTX PRO 6000 Blackwell GPU (cloud Spot VM). About 47 minutes. No failures, exclusions, retries or resumes |

## Experimental design

### Pointer chasing and the oracle

Each stimulus family is one random permutation of 40 invented five-letter box names, listed as cards in a
random order (`src/n12/generate.py`). The oracle chain s₀ → s₁ → … follows the cards from the start box, and the
target is s_k. Each family is built for k = 4 and k = 8 and shares one listing. The window s₀ … s_{k+3} covers the
chain up to three states beyond the target. Names are drawn from a pool of 41,834 pronounceable names
(`data/namepool-v1.json`) whose first tokens are unique within a family. One token is therefore enough to
identify the answer. Every candidate's first-token id is stored with the item.

### Prefix conditions (`src/n12b/stimuli.py`)

| Condition | Thinking prefix | r |
|---|---|---|
| FULL | header + steps 1 … j, all correct | 0, 1, 2, 3 (r = 0 is the copy control) |
| STATE | header + "Done j of k moves. Now at s_j." | 1, 2 |
| WRONG | as FULL, but step j goes to a decoy box D on a disjoint stretch of the same cycle | 1, 2 |
| HEADER | header only ("Need start at s₀ and move k times.") | k |
| IRREL | header + task-neutral filler, token-length matched (±2) to FULL r = 2 | k |

The core design is 128 families × 2 chain lengths × 10 conditions = 2,560 items. A supplement adds 256 families
with only FULL r = 0 and FULL r = 2, which gives the primary cell 384 families. With the copy control and the
supplement, C1 has 3,584 items.

C2 re-uses the model's own reasoning traces from an earlier pilot (`runs/pilot/pilot-v1-run1/raw_cot.jsonl`: 96 traces
generated at P = 1, 3 and 5). They are cut at the model's explicitly stated steps and at the natural end of
thinking (`src/n12b/selfgen.py`), which gives 723 items.

Every prompt has the form below. The boundary between thinking and answer is byte-identical to the one the model
produced in all 96 pilot traces (`design/budget_design_analysis.json`).

```
<system: effort low><user: task><|message_model|><|content_thinking|>PREFIX<|end_message|><|message_model|><|content_text|>ANSWER: Box
```

[`n12b/PREFIX-EXAMPLES.md`](n12b/PREFIX-EXAMPLES.md) shows every condition for one family.

### Variable-loop readout (`src/n12b/shared_forward.py`)

The checkpoint's prelude (layers 0–5) runs once. The core (layers 6–17) then runs P times, and the coda (layers
18–23) reads only the last pass. Each pass restarts from the prelude output and receives messages computed only
from the previous pass. A scoring forward without cache therefore computes the same core states whatever the total
pass count.

The shared forward exploits this. It runs passes 1 … 5 once and executes the coda after every pass, which gives
the exact P = 1 … 5 outputs from one pass through the model: 6 + 12 × 5 + 6 × 5 = 96 decoder-layer visits.
The module mirrors the transformers 5.24.0 code path line by line and never reads the configured pass count.

The **independent-forward reference** (`direct_forward`) sets the pass count and runs the stock model.
Setting the pass count needs care: in transformers 5.24.0, the documented `text_config` override is silently
replaced by the checkpoint's `loop_config.num_passes = 3`. Both fields are therefore set on an explicit
config object.

The runner records the following for every item and every P:
- the 40 candidate log-probabilities under the full-vocabulary softmax;
- the vocabulary argmax;
- the structural check;
- the cosine and norm of the last-position core state between consecutive passes;
- the KL divergence between consecutive exits.

### Validation gate C0 (`n12b/acceptance_criteria.json`)

C0 runs before any C1/C2 item, in every session. It compares each of the 84 validation items at every P (420
comparisons): shared-forward exit against an independent full forward, in the same session. It also repeats
the independent forward for 24 items at P = 3 and P = 5 (48 determinism checks).

The frozen acceptance criteria are tolerances:
- |logit difference| ≤ 0.05;
- normalized log-probability difference ≤ 0.02;
- total variation ≤ 0.005;
- same argmax, unless the top-2 margin is below 0.02.

A failure stops the run with exit code 3. In the run, **all 420 comparisons and all 48 determinism checks were
bitwise identical** (maximum difference 0.0).

### Scoring and statistics (`src/n12b/score.py`, `src/n12b/stats.py`)

The selected answer is the candidate-restricted argmax. Exact ties go to the lowest-credit candidate and are
flagged. The selected answer's chain offset a (relative to the supplied state) gives a category:
- backtrack;
- stay;
- advance;
- target;
- overshoot (r < a ≤ r + 3);
- off-chain.

Progress is Q(a, r) = 0 for a ≤ 0 or off-chain, a / r for 0 < a < r, and 1 for r ≤ a ≤ r + 3. Strict progress,
a pre-registered sensitivity analysis, gives overshoot 0.

Contrasts are computed within each item, averaged within each family, and resampled by family. Verdicts follow the
frozen rule in `stats.classify`; the study verdict follows `stats.study_verdict`.

The full protocol is in [`design/NOTE12B-PROTOCOL.md`](design/NOTE12B-PROTOCOL.md). It includes:
- the outcome-to-claim map;
- the power simulations;
- the interruption-recovery rules.

## Results

Recomputed by `analysis/reproduce_note.py` from the recorded readouts (values in percentage points):

| Primary contrast (FULL, r = 2; 384 families) | Estimate | 95% CI | p (Holm) | Verdict |
|---|---|---|---|---|
| Accuracy P3 − P1 | +0.13 | [0.00, 0.39] | 1.0 | equivalent (bounded null) |
| Accuracy P5 − P3 | −0.13 | [−0.39, 0.00] | 1.0 | equivalent (bounded null) |
| Progress P3 − P1 | **+22.7** | [21.0, 24.3]* | 0.0004 | meaningful increase |
| Progress P5 − P3 | +0.65 | [−0.72, 2.02] | 1.0 | equivalent (bounded null) |

\* The note prints 24.4 for this bound; see [Notes on reported values](#notes-on-reported-values).

The study verdict is MEANINGFUL_EFFECT (progress P3 − P1 only). P = 3 is not a privileged operating point by the
pre-registered rule, and strict progress gives identical contrasts. All validity gates passed: copying accuracy
was 100% at every P, there were no execution failures, and the median candidate mass was ≥ 0.997.

Post hoc diagnostics of the primary cell (not pre-registered; `runs/n12b/exploratory/`):
- At P = 1, 97.5% of selected answers reproduce the supplied state.
- At P = 3, 45.6% advance exactly one transition, and 1 of 768 reaches the target.
- Mean probability on the next state is 1.8% at P = 1, 42.7% at P = 3 and 43.7% at P = 5. Mean target probability
  stays below 1%.

Matched trajectories across P = 1 … 5:

| Trajectory | Post hoc class | Share |
|---|---|---|
| Stable | `STABLE` | 42.4% |
| One advance, stable | `SINGLE_FORWARD_THEN_STABLE` | 47.8% |
| Advance, reversal | `FORWARD_THEN_REVERSAL` | 9.1% |
| Successive advances | `SUCCESSIVE_FORWARD` | 0.4% |
| Other | `OTHER_NONMONOTONIC` | 0.3% |

No trajectory moves from the next state to the target.

Effects of the supplied context:
- With one hop remaining at P = 3, the state-only prefix gives 57.0% accuracy, against 4.7% for the full prefix.
- With a wrong intermediate state (r = 2), mean decoy probability rises from 0.75 at P = 1 to 0.89 at P = 5. No
  prediction names the correct target at any P.

## Repository structure

```
analysis/                 NEW: offline reproduction and analysis entry points (standard library only)
  reproduce_note.py         workflow A: every value in the note; ends "ALL MATCH"
  rescore.py                workflow B: rescore the recorded readouts; rerun the primary analysis
  regenerate_stimuli.py     workflow C: regenerate the stimuli with the frozen generator
  verify_integrity.py       workflow F: hashes, provenance, manifests
  note12_reported.json      every value printed in the note (comparison only, never an input)
  common.py                 shared helpers
examples/                 NEW: workflow D (inspect_item.py) and E (contextual_controls.py)
experiment/               NEW: workflows G and H, gated GPU reruns (run_gpu.py, build_tiny_model.py)
docs/                     NEW: data formats, GPU validation and reruns, extending the experiment
infra/README.md           NEW: how the original run was provisioned (sanitized; nothing to deploy)
publication/              NEW: provenance of every original file; the log sanitizer

design/                   ORIGINAL, frozen: protocol, references, analysis of the 96 pilot traces
n12b/                     ORIGINAL, frozen: manifest, stimuli, acceptance criteria, runner, power analyses,
                          pin verification, offline shared-forward check, prefix examples
src/n12/                  ORIGINAL, frozen: pointer-chasing generator, renderer, oracle check
src/n12b/                 ORIGINAL, frozen: stimuli, shared forward, scorer, statistics, C2 cuts
spike/                    ORIGINAL, frozen: GPU bench module the runner builds on (load, pins, structural checks)
tools/                    ORIGINAL: build, validate, power, simulate, analyse (frozen); explore_n12b.py (post hoc)
tests/                    ORIGINAL, frozen: the pre-registered implementation's tests
data/namepool-v1.json     ORIGINAL, frozen: candidate name pool with token ids
pilot/, runs/pilot/       ORIGINAL: pilot stimuli and the 96 pilot traces cut into the C2 prefixes
runs/n12b/                ORIGINAL records of the one execution
  RESULTS-MANIFEST.json     sha256 of every execution file
  run-20261125T153834Z/     raw_c0 / raw_c1 / raw_c2 readouts, results.json, ANALYSIS.json, environment,
                            sanitized execution log, the code copied to the VM
  exploratory/              post hoc analysis (EXPLORATORY-ANALYSIS.md, tables, trajectories)
tests_artifact/           NEW: tests of this public artifact (not part of the pre-registered protocol)
```

Files marked ORIGINAL are byte-identical to the private research repository, at the freeze tag or at the results
and post hoc commits. Each is listed with its source commit and sha256 in
[`publication/PROVENANCE.json`](publication/PROVENANCE.json).

## Getting started

Python 3.10 or later (tested with 3.12 and 3.14). The offline workflows (A–F) use only the standard library:

```bash
git clone https://github.com/woollard/note-012.git
cd note-012
python3 analysis/reproduce_note.py
```

Optional dependency groups (`pyproject.toml`) are needed only for the following:

| Group | For | Contents |
|---|---|---|
| `stimuli` | the byte-identical stimulus rebuild (workflow C with `--tokenizer`) and the frozen builder/validator tests | `tokenizers==0.22.2` |
| `gpu` | workflows G and H, and the tiny-model tests | `torch==2.9.1`, `transformers==5.24.0`, `accelerate`, `safetensors`, `tokenizers`, `huggingface_hub`, pinned as on the original VM |

The two groups pin different `tokenizers` versions (as in the original), so install them in separate
environments.

## Reproducing the reported results

**A. Reproduce the note.** `python3 analysis/reproduce_note.py` runs nine sections:
1. provenance;
2. stimuli;
3. execution records and the C0 gate;
4. the frozen pre-registered analysis, re-run;
5. validity gates;
6. the primary contrasts;
7. the frozen post hoc analysis, re-run;
8. the post hoc values;
9. SHA256SUMS.

Sections 4 and 7 run the original tools (`tools/analyze_n12b.py`, `tools/explore_n12b.py`) on the recorded
readouts. They require `ANALYSIS.json` and `EXPLORATORY-TABLES.json` to come out **byte-identical**.

Section 8 recomputes the note's post hoc numbers directly from the raw candidate log-probabilities. It uses the
frozen scorer's selected answer.

`--json PATH` writes every check.

**B. Rescore.** `python3 analysis/rescore.py` scores all 21,535 rows with the frozen scorer and writes
`scored_rows.csv` under `runs/public-rescore-*/`. It reruns the primary analysis and checks that it is identical
to the frozen `ANALYSIS.json`. `--progress strict` reruns it with strict progress.

**D. Inspect an item.** `python3 examples/inspect_item.py` prints, for one item:
- the prefix and the oracle chain;
- at each P: the selected answer, its offset and category, the probability on the supplied, next and target
  states, and the change in core state.

The default is the post hoc analysis's own example of a "one advance, stable" trajectory. `--trajectory CLASS`
selects another class; an item id selects any item, including C2.

**E. Contextual controls.** `python3 examples/contextual_controls.py [--family ID --k 4|8]` shows every prefix
condition of one family side by side across P.

**F. Integrity.** `python3 analysis/verify_integrity.py`.

## Stimulus generation and validation

**C. Regenerate.** `python3 analysis/regenerate_stimuli.py` imports the frozen builder (`tools/build_n12b_stimuli.py`)
unchanged and regenerates every family, chain, decoy, oracle window, candidate list and rendered prompt. It
compares each field with `n12b/n12b_stimuli.json`. It also re-cuts the 723 C2 prefixes from the pilot traces.

Two parts need the model's tokenizer and are not rebuilt without it: the IRREL filler, which is length-matched in
tokens, and the stored `n_tokens`.

`--tokenizer PATH` supplies the tokenizer and runs the full rebuild. Use the `tokenizer.json` of the pinned
revision, sha256 `7f332727…`; the script checks it. The frozen builder then runs in a temporary copy of the
repository, and its output must equal the frozen file byte for byte. The frozen independent validator
(`tools/validate_n12b_stimuli.py`), which re-derives every oracle field from the rendered text, must pass and
reproduce `n12b/stimuli_validation.json`.

The tokenizer is not redistributed here.

## Running the experiment again

**G. GPU validation** and **H. reruns** use `experiment/run_gpu.py`, which wraps the frozen runner
(`n12b/run_n12b.py`) without changing it. They are documented in [`docs/gpu.md`](docs/gpu.md). **Neither was
executed while preparing this repository.** Both need:
- your own CUDA GPU (the original run used 96 GB);
- the `gpu` dependency group;
- a download of the pinned checkpoint (about 19.5 GB) from the upstream model repository.

Both are refused unless you approve them in `execution.json`. A full rerun also needs `--confirm-full`. Outputs
always go to a new `runs/public-*` directory, never to `runs/n12b/`, and nothing is uploaded.

| Mode | What runs | Needs |
|---|---|---|
| `tiny` | the runner on a tiny random-weight model with the real layer layout, CPU, `--small` | `local/offline-bench/tiny` (`experiment/build_tiny_model.py`) |
| `smoke` (G) | C0 on 6 validation items plus 10 C1 and 5 C2 items, with the real checkpoint | `"gpu-smoke": approved`, `--download-weights` |
| `full` (H) | the complete frozen protocol: C0, 3,584 C1 and 723 C2 items | `"public-rerun-full": approved`, `--download-weights`, `--confirm-full "n12b-v1 full rerun"` |

The shared-forward equivalence was validated on the original hardware and software stack. **It has not been
revalidated on any other hardware.** The C0 gate exists to check exactly that, and a new run is only
interpretable if its own C0 passes. Bitwise identity should not be expected on other GPUs, drivers or kernels; the
frozen gate is tolerance-based.

## Computational environment

**Offline workflows.** Python 3.12 and 3.14 on macOS (arm64), standard library only.

**Original execution.** One cloud Spot VM:
- 1 × NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), driver 580.178.04, CUDA 12.9;
- Python 3.12.3;
- torch 2.9.1+cu129, transformers 5.24.0.

The complete package list is in `runs/n12b/run-20261125T153834Z/pip-freeze.txt`.

The runner's wall time was 2,831 s (about 47 minutes), including the checkpoint download. [`infra/README.md`](infra/README.md) describes
the original provisioning, sanitized. No hosted infrastructure or support is provided with this repository.

## Differences from the original implementation

- **No change to any frozen file.** All 41 redistributed frozen files match the frozen manifest. Every record
  matches `RESULTS-MANIFEST.json`, apart from the sanitized log below.
- **Not redistributed:**
  - the upstream `tokenizer.json`: it is upstream's artifact; obtain it from the pinned revision;
  - the pre-freeze design proposal, which compares alternative designs and includes budget planning;
  - the compute-budget projection and its tool;
  - the original execution log, replaced by a sanitized copy (next item);
  - the code bundle uploaded to the VM: each of its 33 files was verified byte-identical to the freeze commit;
  - the spending and launch ledgers;
  - the provisioning and supervision logs;
  - figures.

  Each item is listed with its reason in `publication/PROVENANCE.json`.
- **Sanitized execution log.** `n12-spike.sanitized.log` replaces the private cloud project id, storage bucket and
  service account with placeholders. Nothing else changes (`publication/sanitize_log.py`). The original's sha256 is
  in `RESULTS-MANIFEST.json` and `PROVENANCE.json`.
- **Budget figures.** The frozen manifest and protocol contain compute-budget planning figures. They are kept
  unchanged because they are part of the frozen record, and they are not billing records.
- **New code:** `analysis/`, `examples/`, `experiment/` and `tests_artifact/`. It calls the frozen code and never
  modifies it. The new tests were written for this publication and were not part of the pre-registered protocol.
- **History.** This repository has a new, single-commit history. It does not recreate the original tags or
  commits; the original identifiers are cited for provenance only.

## Notes on reported values

**Upper CI bound for progress P3 − P1.** The note prints the 95% CI as 21.0–24.4. The frozen record gives
0.2434896, which is 24.3 at one decimal. The printed 24.4 matches rounding a four-decimal value (0.2435) a second
time. Everything else is unaffected:
- the estimate;
- the lower bound;
- the 90% interval;
- the p-value;
- every verdict.

`analysis/note12_reported.json` documents the discrepancy, and the reproduction reports it explicitly; it does
not silently match either value.

**"Bitwise identical" and the C0 gate.** The note reports the observed result: 420/420 comparisons and 48/48
determinism checks were bitwise identical. The pre-registered acceptance criterion was the tolerance rule above,
which bitwise identity trivially satisfies.

**Trajectory labels.** "Other" in the note includes `OTHER_NONMONOTONIC`, as well as trajectories that involve an
off-chain answer; there are none in the primary cell.

## Reproducibility status

| | Status |
|---|---|
| Every value in the note from the recorded readouts | reproduced offline (`ALL MATCH`, one documented misprint) |
| Frozen pre-registered analysis output | byte-identical on re-run |
| Frozen post hoc analysis output | byte-identical on re-run |
| Stimuli | regenerated identically without the tokenizer, except for the token-dependent parts; byte-identical with it (verified before publication with the pinned tokenizer) |
| Frozen unit tests (`tests/`) | pass (22 with the standard library; 30 with the tokenizer). The 8 tiny-model tests were not run |
| GPU readout (C0, C1, C2) | not re-executed. Requires your own GPU and approval (workflows G and H) |

## Tests

```bash
python3 -m unittest discover -s tests_artifact -v              # this artifact (~20 s)
python3 -I -m unittest discover -s tests -p 'test_n12b*.py'    # the frozen pre-registered tests (~2.5 min)
```

The frozen tests: 22 pass and 16 skip with the standard library only (verified on Python 3.12). With the `stimuli`
group installed and the pinned `tokenizer.json` placed at `local/tokenizer/tokenizer.json` (git-ignored), the
builder and validator tests also run: 30 pass, and 8 skip. The 8 that skip need the tiny model (`docs/gpu.md`)
and were not run for this publication.

## Limitations

The study's limitations are in the note:
- a predicted chain position does not establish internal sequential traversal;
- the forced-answer intervention and the prefix format may shape behaviour;
- post-training at P = 3 prevents attributing saturation to the recurrent architecture alone.

The post hoc diagnostics are exploratory and were not pre-registered. Every claim is conditional on:
- externally supplied (or archived self-generated) prefixes;
- 40-box pointer chasing;
- low effort;
- one checkpoint.

## Citation

Please cite the note; [`CITATION.cff`](CITATION.cff) has the details.

> Woollard, D. M. (2026). *One More Step: Behavioral Progress Without Task Completion in a Looped Transformer*.
> Experiment Note 12, Standard AI. https://labs.standard.ai/notes/Note-12.pdf

The model is TML-d24-varloop-research by Thinking Machines Lab, Inc., released under the Apache License 2.0.

## License

The code and the author's data are licensed under the [Apache License 2.0](LICENSE). Copyright 2026
David M. Woollard; see [`NOTICE`](NOTICE).

The recorded readouts and the pilot reasoning traces were produced by TML-d24-varloop-research (Thinking Machines
Lab, Apache-2.0), and the name pool records token ids from its tokenizer. No model weights or tokenizer files are
included. Use of the model is subject to its license and to Thinking Machines Lab's Model Acceptable Use Policy.
