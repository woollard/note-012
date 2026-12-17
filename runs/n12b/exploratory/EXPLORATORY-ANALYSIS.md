# Note 12b: exploratory analysis of the existing records (POST HOC)

**Status.** Every analysis in this report is **post hoc and exploratory**. None of it is pre-registered, and none of it modifies or adds to the confirmatory results.

**What is unchanged:**
- the frozen analysis (`run-20261125T153834Z/ANALYSIS.json`, sha256 `021a0e17…`);
- the primary verdict (MEANINGFUL_EFFECT, carried by progress P3 − P1 = +0.227; target in both steps and progress P5 − P3 are bounded nulls);
- the results manifest and results commit `4387900`.

**Inputs:** the frozen stimuli and the raw records of that run only. No model inference and no cloud spending.

**Code and outputs:**
- `tools/explore_n12b.py` → `EXPLORATORY-TABLES.json`, `exact_advancement.csv`, `trajectories.csv`.
- `tools/figures_explore_n12b.py` → `figures/E1–E5` (PDF and PNG).

**Selected answer.** The selected answer is the frozen scorer's: the candidate-restricted argmax, with exact ties going to the lowest-credit candidate. There are 1–2 exact ties per P in the primary cell, and 10–23 per P across all C1 items.

**Interpretation rule.** All quantities are behavioural: *which chain state the forced answer names*. None of them is evidence that the model internally traversed intermediate states, and this report never reads them that way.

---

## 0. Reconciliation of counts and denominators

| Set | Items | Families | Rows (× 5 P) |
|---|---|---|---|
| C1 total | 3,584 | 384 (128 full design + 256 supplement) | 17,920 |
| Primary cell (FULL, r = 2) | 768 = 384 families × 2 k | 384 | 3,840 |
| FULL r = 0 (copy control) | 768 | 384 | |
| FULL r = 1 and r = 3; STATE r = 1 and 2; WRONG r = 1 and 2 | 256 each (128 families × 2 k) | 128 | |
| HEADER, IRREL | 128 each per k (k = 4: r = 4; k = 8: r = 8) | 128 | |
| C2 (self-generated) | 723 cuts from 96 pilot traces | 8 pilot families | 3,615 |

**The 345 STAY → ADVANCE transitions** (primary cell, P1 → P3) come from the full P1 → P3 transition matrix over 768 items. The matrix sums to 768:

| P1 → P3 | Items |
|---|---|
| STAY → STAY | 403 |
| **STAY → ADVANCE** | **345** |
| BACKTRACK → STAY | 13 |
| BACKTRACK → ADVANCE | 3 |
| ADVANCE → ADVANCE | 2 |
| STAY → TARGET | 1 |
| ADVANCE → STAY | 1 |

- This reproduces the frozen report exactly.
- An earlier exploratory pass that broke ties alphabetically gave 346. The difference is entirely due to exact ties, and that pass has been replaced.
- The P3 → P5 matrix: 357 STAY → STAY, 301 ADVANCE → ADVANCE, 60 STAY → ADVANCE, 49 ADVANCE → STAY, 1 TARGET → ADVANCE (sum 768).

---

## 1. Exact advancement distributions (argmax; every observation in the denominator)

Offset a = (chain index of the answer) − (index of the supplied state). In the tables, "+1", "+2" and "+3 or more" mean advances that stop short of the target. Full per-k tables are in `exact_advancement.csv`; the figure is E1.

**Full prefix, by remaining hops r:**

| Cell | P | n | backtrack | stay | +1 | +2 | target | off-chain |
|---|---|---|---|---|---|---|---|---|
| FULL r = 1 | 1 / 3 / 5 | 256 | 0 / 0 / 0 | 256 / 244 / 237 | — | — | 0 / 12 / 19 | 0 |
| FULL r = 2 | 1 | 768 | 16 | 749 | 3 | — | 0 | 0 |
| | 3 | | 0 | 417 | 350 | — | 1 | 0 |
| | 4 | | 0 | 365 | 403 | — | 0 | 0 |
| | 5 | | 0 | 406 | 362 | — | 0 | 0 |
| FULL r = 3 | 1 | 256 | 5 | 226 | 23 | 2 | 0 | 0 |
| | 3 | | 0 | 87 | 165 | 3 | 0 | 1 |
| | 5 | | 1 | 85 | 166 | 4 | 0 | 0 |

**State only and header only:**

| Cell | P | stay | +1 | +2 | +3 or more | target | off-chain |
|---|---|---|---|---|---|---|---|
| STATE r = 1 (n = 256) | 1 / 3 / 4 / 5 | 170 / 106 / 91 / 130 | — | — | — | 83 / 146 / 164 / 126 | 0 |
| STATE r = 2 (n = 256) | 1 / 3 / 5 | 203 / 111 / 116 | 47 / 136 / 139 | — | — | 0 / 0 / 1 | 1 / 0 / 0 |
| HEADER k = 4 (from start, n = 128) | 1 / 3 / 5 | 8 / 1 / 0 | 85 / 43 / 34 | 7 / 64 / 75 | 2 / 10 / 6 | 0 | 25 / 10 / 12 |
| HEADER k = 8 (n = 128) | 1 / 3 / 5 | 11 / 1 / 6 | 27 / 30 / 25 | 4 / 51 / 51 | 17 / 12 / 12 | 1 / 0 / 0 | 60 / 31 / 32 |

**Is the advancement limit one hop?**
- **From a written intermediate state (full prefix), yes, and consistently.** At r = 2 and r = 3, essentially every advance is exactly one hop: 350–403 items at r = 2, 165–170 at r = 3. Two-hop advances are 2–4 of 256 at r = 3, and target hits are 0–1. Additional depth beyond P = 3 creates no measurable population of multi-hop advances.
- **The written-state limit is not a general one-hop ceiling.**
  - With no steps written (header only, or length-matched irrelevant text), the modal answer at P ≥ 3 is **two hops from the start**: 64–75 of 128 at k = 4, and 51 at k = 8. A further 6–15 items sit 3 or more hops out.
  - In the model's own pilot traces (C2), +2 and +3 answers occur at r ≥ 3. For example, at r = 3–4 and P = 5: 72 at +1, 20 at +2, 9 at +3.
- **One-hop-left anomaly with the full prefix.** With one hop left and the full prefix, the model almost never takes the single remaining step: 0 of 128 at k = 4 for every P, and 12–19 of 128 at k = 8 for P ≥ 3. It names the last written state instead (§4).

---

## 2. Item-level argmax trajectories across P = 1–5 (figure E3, `trajectories.csv`)

**Class definitions:**
- **Stable:** the same offset at every P.
- **One forward step:** a single increase, then stable.
- **Successive forward:** two or more increases, no decrease.
- **Forward then reversal:** an increase followed later by a decrease.
- **Other non-monotonic:** a decrease first, or a path through off-chain.

| Cell | n | stable | one forward step | successive forward | forward then reversal | other |
|---|---|---|---|---|---|---|
| FULL r = 1 | 256 | 235 (91.8%) | 18 (7.0%) | 0 | 3 (1.2%) | 0 |
| FULL r = 2 | 768 | 326 (42.4%) | 367 (47.8%) | 3 (0.4%) | 70 (9.1%) | 2 (0.3%) |
| FULL r = 3 | 256 | 92 (35.9%) | 139 (54.3%) | 4 (1.6%) | 16 (6.2%) | 5 (2.0%) |
| STATE r = 1 | 256 | 100 (39.1%) | 65 (25.4%) | 1 (0.4%) | 38 (14.8%) | 52 (20.3%) |
| STATE r = 2 | 256 | 98 (38.3%) | 100 (39.1%) | 1 (0.4%) | 29 (11.3%) | 28 (10.9%) |

**Most frequent primary-cell patterns** (offsets at P1..P5):

| Pattern | Items |
|---|---|
| 0 0 0 0 0 | 325 |
| 0 0 1 1 1 | 270 |
| 0 0 0 1 1 | 43 |
| 0 0 1 1 0 | 34 |
| 0 1 1 1 1 | 28 |

- The typical forward revision is a **single +1 step that first appears at P = 3** and then persists.
- All three "successive forward" cases in the primary cell start from a P1 backtrack (for example −2 → 0 → 0 → 1 → 1). None advances +1 and then +2.
- Reversals are mostly 1 → 0 at P = 5 (the 0 0 1 1 0 pattern).

**Representative examples** (`EXPLORATORY-TABLES.json` → `2_trajectory_examples`):

| Item | Offsets P1..P5 | Answers | Supplied state → target |
|---|---|---|---|
| `n12b-v1-0000-k04-FULL-r2` | 0 1 1 1 1 | Natan, Neser ×4 | Natan → Rebon |
| `n12b-v1-0007-k04-FULL-r2` | 0 0 1 1 0 | Lupet, Lupet, Dulol, Dulol, Lupet | Lupet → Gosim |
| `n12b-v1-0000-k08-FULL-r1` | 0 0 1 1 1 | the one-hop-left target reached from P3 | Vefes → Boloz |
| `n12b-v1-0000-k04-STATE-r1` | 1 1 1 1 0 | correct at P1–P4, reverts to the supplied state at P5 | |

STATE trajectories are noticeably less monotonic: 20% "other" and 15% reversals, against 9% reversals in the primary cell.

---

## 3. Probability mass along the chain (full 40-way distributions; figure E2)

**Mean probability by offset** (renormalized over the 40 candidates):

| Cell | P | stay (0) | +1 | +2 | +3 | target | Target in top 2 / top 3 | Target mass > stay mass |
|---|---|---|---|---|---|---|---|---|
| FULL r = 2 | 1 | 0.925 | 0.018 | 0.001 | | **0.001** | 0.5% / 2.7% | 0% |
| | 3 | 0.548 | 0.427 | 0.007 | | **0.007** | 2.3% / 24% | 2.3% |
| | 5 | 0.547 | 0.437 | 0.005 | | **0.005** | 2.5% / 21% | 1.8% |
| FULL r = 3 | 1 | 0.804 | 0.112 | 0.009 | 0.001 | 0.001 | | |
| | 3 | 0.373 | 0.520 | 0.049 | 0.004 | 0.004 | | |
| | 5 | 0.367 | 0.484 | **0.070** | 0.006 | 0.006 | | |
| FULL r = 1 | 1 / 3 / 5 | 0.994 / 0.941 / 0.928 | | | | 0.001 / 0.058 / 0.071 | | |
| STATE r = 1 | 1 / 3 / 5 | 0.417 / 0.429 / 0.538 | | | | 0.256 / 0.489 / 0.429 | 72% / 80% / 89% (top 2) | |

**Paired within-item change in target mass (primary cell):**
- P1 → P3: mean +0.006 (median +0.0002); 83% of items increase.
- P3 → P5: mean −0.001; 36% of items increase.

**Argmax limit vs distribution limit:**
- **For the full prefix they coincide.** Depth moves mass from the supplied state to the next state, but almost none past it. The target never holds more than about 1% of the mass at r = 2.
- The only multi-hop tail is at r = 3, where mass at +2 grows from 0.009 (P1) to 0.049 (P3) to 0.070 (P5). It is real but small, and it rarely becomes the argmax (3–4 of 256).
- From the start state (header only, k = 4), mass two hops out rises from 0.05 at P1 to 0.29 at P3 and 0.32 at P5. Here the distribution is diffuse: off-chain mass is 0.27–0.65.
- So in both contexts, depth from P1 to P3 shifts the distribution by about one hop, and beyond P3 it changes little.

---

## 4. Full prefix vs state only (prefix-history dependence)

**One-hop-left target accuracy, by k:**

| | k = 4: P1 / P3 / P5 | k = 8: P1 / P3 / P5 | Prompt tokens (k = 4 / k = 8) |
|---|---|---|---|
| FULL r = 1 | 0 / 0 / 0 | 0 / 0.09 / 0.15 | 637 / 681 |
| STATE r = 1 | 0.45 / 0.72 / 0.52 | 0.20 / 0.42 / 0.46 | 618 / 618 |

**Family-paired (same family, k, supplied state and target):**
- STATE − FULL target accuracy is +0.32 (P1), +0.52 (P3), +0.59 (P4) and +0.42 (P5).
- The discordant pairs fall almost entirely one way. At P3, STATE alone is correct in 137 pairs, FULL alone in 3, both in 9 and neither in 107 (n = 256).

**Competing explanations visible in the existing records:**

1. **Position of the needed card in the listing (recency or retrieval position).** STATE accuracy rises steeply with how late the needed card (s_j's card) appears in the prompt's listing:
   - P1: 0.16 (early) → 0.23 (middle) → 0.55 (late);
   - P3: 0.29 → 0.63 → 0.76;
   - P5: 0.39 → 0.49 → 0.59.

   FULL accuracy is about 0.05 at every position (figure E4). The STATE success therefore depends strongly on a retrieval-position factor that FULL does not show. The card positions are identical across the two conditions within a family, so position alone cannot explain the gap, but it qualifies what STATE success consists of.
2. **Wording of the final line and an implicit completion cue.**
   - FULL ends `Move j: <prev> -> <s_j>.`, the same form as the model's own final step lines. At r = 0 that line *is* the answer, and copy accuracy is 1.000.
   - STATE ends `Done j of k moves. Now at <s_j>.`, which states explicitly that moves remain.
   - With the full prefix, the answer at r = 1 is the last written state in 93–100% of items: the model behaves as if the written trace were complete.
3. **Explicit move count.** Only STATE states "j of k". It is a cue to the number of remaining moves, absent from FULL except through step labels.
4. **Prefix length and history.** Both co-vary with k in FULL (637 vs 681 tokens) but not in STATE (618 for both). Yet FULL does better at k = 8 than at k = 4, and STATE better at k = 4 than at k = 8. Neither is a monotone length effect.
5. **The STATE k-effect at identical length.** The STATE prefixes for k = 4 and k = 8 differ only in the numbers in "Done j of k" and "move k times". Their accuracies differ (0.72 vs 0.42 at P3), so count wording matters.

**Conclusion of §4.** The STATE advantage at r = 1 is large and consistent. However, history, final-line wording, the explicit remaining-count cue and prefix length are **not separable** in this design. The difference is therefore **not attributed to reasoning history specifically.**

At r = 2 the two conditions behave alike: both answer about +1 at P ≥ 3, and the target is about 0 in both. The difference-in-differences for P1 → P3 progress is +0.055 (frozen secondary).

---

## 5. Incorrect intermediate state (WRONG; figure E5)

**Selected answers:** the decoy itself (D, "follow-stay") in 243–256 of 256 items at every P and both r. There are no decoy-chain advances beyond 4 of 256 (at r = 2, P1), and the prompt-correct target is never selected.

**Mean probability mass, P1 / P3 / P5:**

| Candidate | r = 1 | r = 2 |
|---|---|---|
| Decoy D (supplied) | 0.931 / 0.845 / 0.914 | 0.754 / 0.827 / 0.892 |
| Decoy + 1 | 0.013 / 0.009 / 0.005 | 0.051 / 0.026 / 0.012 |
| Decoy + 2 | — | 0.0065 / 0.0014 / 0.0005 |
| Prompt-correct target s_k | 0.0005 / 0.0013 / 0.0005 | 0.0016 / 0.0006 / 0.0003 |
| True state the step should have reached, s_j | 0.001 / 0.049 / 0.013 | 0.002 / 0.043 / 0.014 |
| Last correct written state, s_{j−1} | 0.023 / 0.081 / 0.058 | 0.074 / 0.077 / 0.068 |

Median entropy at r = 2: 0.91 / 0.58 / 0.35 nats.

**Reading:**
- Extra computation does **not** advance along the incorrect trajectory: mass on decoy + 1 and decoy + 2 falls with P.
- It does **not** recover the prompt-correct answer.
- At r = 2 it **reinforces the supplied incorrect state**: D's mass rises and entropy falls.
- At P = 3 a little mass moves to the true state (about 4–5%) and to the last correct state (about 8%), without changing the selected answer. It recedes by P = 5.
- This contrasts with the correct full prefix, where depth does add one hop. With a wrong final step, the model advances neither along the decoy chain nor along the true chain.

---

## 6. Convergence vs behaviour (per-item diagnostics recorded in the run)

Medians of the full-vocabulary KL divergence between consecutive exits, and of the cosine similarity of the last-position core state between consecutive passes:

| Cell, trajectory group | n | KL P2\|P1 | KL P3\|P2 | KL P4\|P3 | KL P5\|P4 | cos P2\|P1 → P5\|P4 |
|---|---|---|---|---|---|---|
| FULL r = 2, stable stay | 325 | 0.040 | 0.055 | 0.011 | 0.008 | 0.858 → 0.980 |
| FULL r = 2, advanced by P5 | 362 | 0.095 | **2.06** | 0.028 | 0.017 | 0.857 → 0.976 |
| FULL r = 2, other | 81 | 0.089 | 1.87 | 0.070 | 0.267 | 0.860 → 0.977 |
| FULL r = 1, stable stay | 235 | 0.004 | 0.001 | 0.0004 | 0.0002 | 0.876 → 0.979 |
| FULL r = 1, correct at P5 | 19 | 0.020 | 1.95 | 0.057 | 0.121 | 0.862 → 0.979 |
| STATE r = 1, correct at P5 | 126 | 0.300 | 0.305 | 0.028 | 0.042 | 0.853 → 0.983 |
| STATE r = 1, stable stay | 65 | 0.289 | 0.104 | 0.019 | 0.011 | 0.860 → 0.987 |

- Answer-distribution change concentrates at P2 → P3 for items that advance or become correct. That is the step where their argmax changes, so this is partly tautological.
- After P = 3, every group converges: KL at most about 0.03 for the main groups, and cosine 0.96–0.99.
- Core-state similarity is almost the same across behavioural groups (within about 0.01 at each step). The representation converges whether the answer stays, advances or becomes correct.
- Stable-stay items under the full prefix at r = 1 are the most converged throughout: KL about 0.001.
- Correct-answer groups are small (19 for FULL r = 1), so these comparisons are descriptive only.

---

## 7. Self-generated prefixes (C2, exact bins; `exact_advancement.csv`, rows `SELF|…`)

**Exact bins, P1 / P3 / P5:**

| r | Stay | Target | Other advances |
|---|---|---|---|
| r = 1 (n = 64) | 56 / 40 / 37 | 7 / 23 / 26 | — |
| r = 2 (n = 74) | 44 / 16 / 10 | 3 / 17 / 17 | +1: 23 / 41 / 47 |
| r = 3–4 (n = 112) | | | at P5: +1 72, +2 20, +3 9 |

- Multi-hop advances and target hits are more common in the model's own traces than with our externally supplied prefixes.
- **Confounds:** the model's traces differ in format, verbosity and wording. Most of them (467 of 553 cuts with r ≥ 1) name the target somewhere, usually in a restated listing, yet target hits are *higher* when the target is not named (P3: 0.21 vs 0.07).
- That split is confounded with r and with trace length, and the cells are small. This remains descriptive.

---

## 8. Which architectural interpretations does the existing evidence support?

These are post hoc assessments only. No new confirmatory claim is made.

| Interpretation | Assessment |
|---|---|
| Extra loop depth (P1 → P3) moves the answer **about one chain position further** than the last supplied state, and saturates by P3 | **Supported** (frozen primary + §1–3). It holds both from a written intermediate state (0 → +1) and from the start (+1 → +2). The representation converges after P3 |
| Depth enables **multi-hop** advancement beyond the supplied state that grows with P | **Not supported for written-state prefixes.** The argmax shows ≤ 4 of 256 two-hop advances, and the distribution only a small +2 tail (≤ 7% mass at r = 3). Two-hop answers occur only from the start state or in self-generated traces, where format and content differ |
| Internal depth **substitutes for written steps up to reaching the answer** | **Not supported.** Target accuracy and target mass stay about 0 at r ≥ 2 for every P, and full-prefix r = 1 rarely takes the last step |
| The model **recomputes from the prompt** rather than continuing from the supplied text | **Not supported.** With a wrong state it follows and reinforces the decoy; the prompt-correct target gets about 0 mass |
| P = 3 is a **peak** (privileged) | **Not supported as a peak** (frozen rule). The pattern is saturation at P3, with minor reversals at P5 (9% of primary-cell items) |
| The full-prefix / state-only gap at r = 1 reflects **dependence on reasoning history** | **Not established.** It is confounded with final-line format (a completion cue), the explicit remaining-move count and prefix length. STATE success is strongly position-dependent (retrieval recency) |
| Behavioural progress shows **internal sequential traversal** | **Not addressable** with these data, by design |

**Open questions** (would need new, separately approved work):
1. Why advancement from a written intermediate state stops at one hop while from the start it reaches two.
2. Which surface cue suppresses the final step in full-prefix r = 1.
3. Whether the C2 multi-hop answers reflect the model's own format.

---

## Files

| File | Contents |
|---|---|
| `runs/n12b/exploratory/EXPLORATORY-TABLES.json` | All tables in this report, machine-readable |
| `runs/n12b/exploratory/exact_advancement.csv`, `trajectories.csv` | Flat tables |
| `runs/n12b/exploratory/figures/E1_exact_advancement` | Candidate figure: exact advancement distributions |
| `…/E2_mass_along_chain` | Candidate figure: probability mass along the chain |
| `…/E3_trajectories` | Candidate figure: trajectory classes |
| `…/E4_state_vs_full_listing_position` | Candidate figure: full vs state, by listing position |
| `…/E5_wrong_state_mass` | Candidate figure: wrong-state probability mass |
| `tools/explore_n12b.py`, `tools/figures_explore_n12b.py` | Code |

Every figure carries a "post hoc exploratory" label.
