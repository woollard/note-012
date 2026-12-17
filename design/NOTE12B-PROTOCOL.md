# Note 12b protocol: controlled explicit progress × internal loop depth (Design C)

**Version:** n12b-v1. **Status: FROZEN** at git tag `n12b-v1-manifest` (owner approval 2026-11-25). The tagged commit contains `n12b/MANIFEST-n12b-v1.json`, the sha256 of every file that defines the experiment.

**Authorized:**
- The freeze and execution preparation.
- An incremental execution ceiling of **$5**, covering validation, provisioning, storage, execution, interruptions and teardown.

**Not yet authorized:** GPU provisioning and model inference. A launch needs separate, explicit approval. Design A-lean is not authorized.

**Relation to Note 12:** a new study.
- The pilot (`pilot-v1`) and calibration (`calib-v1`) remain closed investigations. Their gates are not reopened and their observations are never pooled with this study.
- Archived pilot material is used only in two ways: as text prefixes in the secondary arm C2, and as a diagnostic numerical reference in C0.

---

## 1. Question and scope of claims

**Question.** When part of a pointer-chasing computation is already written in the thinking channel, does extra internal loop depth (P = 1 → 3 → 5) change *where on the oracle chain the forced answer lands*, relative to the last supplied state?

**Behavioural progress is not evidence of internal sequential computation.**
- Every outcome in this study is behavioural: which chain state the forced answer names.
- Predicting a later chain state does **not** establish that the model internally traversed the intermediate states. It could reach that state by other routes, for example a shortcut association, or partial computation combined with a guess.
- The study therefore never claims that the model "computed k hops internally". It claims, at most, that depth changes how far along the chain its answer lands.
- The per-pass diagnostics from the shared forward (§6f) are descriptive. They also cannot establish internal traversal.

**Two kinds of reasoning text, kept apart in every claim:**

| | Source of the reasoning text | Arm | Claims it can support |
|---|---|---|---|
| **Externally supplied** | Written by us, in the model's own step format | C1 (primary + controls) | Where answers land given a *supplied* state; dependence on the written history; following vs overriding a wrong state |
| **Self-generated** | The model's own pilot-v1 traces (generated at P = 1, 3, 5), cut at its own step boundaries | C2 (secondary only) | Whether the C1 pattern also holds on text the model wrote itself; trace-source P vs evaluation P |

No claim about *spontaneous* reasoning behaviour (trace length, step allocation) follows from this study.

---

## 2. Model, readout and shared forward

**Model:**
- `thinkingmachines/TML-d24-varloop-research` at revision `c90921bd5f78df6c8168173b9f8a3a850320c594`.
- Software: transformers 5.24.0, torch 2.9.1+cu129, eager attention, BF16 experts, fp32 logits after the softcap.
- P ∈ {1, …, 5}; P = 6–8 are excluded.

**Pins verified on 2026-11-25** (`n12b/pin_verification.json`; read-only metadata requests):
- The revision resolves (the API returns the same sha).
- Upstream `tokenizer.json` sha256 is `7f332727…36dd6`, identical to the frozen local tokenizer.
- Upstream main shard sha256 is `79e60b65…a64595`, identical to the pin in `bench.s1_download`.
- `config.json`'s git blob is identical to the local snapshot.
- At run time: `bench.s1_download` downloads by revision and verifies the shard hash, and the runner verifies the downloaded `tokenizer.json` against the frozen hash. Both checks are fatal on mismatch.

**Forced answer.** Each prompt is the effort-low system message, then the user task, then:

`<|message_model|><|content_thinking|>` + PREFIX + `<|end_message|><|message_model|><|content_text|>ANSWER: Box`

- The boundary is byte-identical to the native thinking-to-answer transition seen in 96/96 pilot traces.
- We read the next-token log-softmax at the 40 candidate names' first tokens, which are unique within each family.
- Nothing is generated after termination.

**Shared forward** (`src/n12b/shared_forward.py`):
- One forward pass returns the P = 1…5 outputs by running the coda after each pass: 96 layer visits.
- Offline, on the tiny model with a non-trivial message path, it is **bitwise identical** to independent full forwards for every P, in fp32 and bf16, at lengths 17 / 300 / 1,100.

**Mandatory execution gate C0.** This runs in every session before any C1/C2 work. It is never resumed, and its tolerances (`n12b/acceptance_criteria.json`) are frozen and are never loosened after a failure.

| Criterion (each of 84 val items × P = 1..5, against an independent full forward in the same session) | Threshold |
|---|---|
| max \|Δ logit\| (full vocabulary, answer position) | ≤ 0.05 |
| max \|Δ\| of the 40-way normalized log-probs | ≤ 0.02 |
| total-variation distance between the 40-way distributions | ≤ 0.005 |
| identical argmax whenever the direct top-1 − top-2 margin is ≥ 0.02 | 100% |
| structural: 96 visits and 5 exits (shared); V2–V5 at every P switch (direct) | all |
| determinism baseline: a second direct forward at P = 3 and P = 5 on 24 items, within the same tolerances | all |

- On any failure the runner exits with code 3, C1/C2 never start, and the supervisor does not retry.
- The validation set has 84 items:
  - 12 fresh families (`n12b-v1-val`) × 6 representative prefixes (shortest to longest), mean 750 tokens;
  - plus the 12 longest self-generated prefixes, up to 1,763 tokens.
- The archived pilot reference (72 items × 5 P) is diagnostic only.

---

## 3. Stimuli (`n12b/n12b_stimuli.json`, sha256 `d57cd99a…`)

- **Families:** 40 nonce-named boxes; start cycle ≥ 33; unique first tokens; k ∈ {4, 8}.
- **Full secondary factorial:** 128 families × 20 items = 2,560.
- **Primary-cell supplement:** 256 families × (FULL r = 2, FULL r = 0) × 2 k = 1,024 items.
- **Primary cell:** 384 families × 2 k = **768 items**.

| Condition | Thinking prefix | r | Competing explanation addressed |
|---|---|---|---|
| **FULL** | header + correct steps 1…j | 0, 1, **2**, 3 | — (main manipulation; r = 0 is the copy control) |
| **HEADER** | header only | k | No supplied progress |
| **STATE** | header + "Done j of k moves. Now at s_j." | 1, 2 | Depth acts on the written step *history* rather than the current state |
| **WRONG** | as FULL, but step j goes to a decoy D on a disjoint chain | 1, 2 | Apparent progress is recomputation from the prompt rather than advancement from the supplied state |
| **IRREL** | header + task-neutral lines, length-matched (±2 tokens) to FULL r = 2 | k | Thinking-block length or format, rather than state, drives effects |

- Examples of every condition: `n12b/PREFIX-EXAMPLES.md`.
- Independent validation, by parsing the rendered text only: `n12b/stimuli_validation.json`, ALL_PASS.
  - 0 failures.
  - IRREL length difference from −1 to +1 tokens.
  - The copy-last-name heuristic scores 0.00 for r ≥ 1.
  - The supplement cells are balanced (256 families each).

---

## 4. Outcomes and the scoring audit (`src/n12b/score.py`)

**Categories.** Each row is classified by where the candidate-restricted argmax lands, relative to the supplied state s_j and the target s_k = s_{j+r}. The on-chain window is s_0…s_{k+3}.

| Category | Definition | `target` | `progress` Q | `progress_strict` |
|---|---|---|---|---|
| BACKTRACK | s_i, i < j | 0 | 0 | 0 |
| STAY | s_j (correct when r = 0) | 0 (1 if r = 0) | 0 | 0 |
| ADVANCE | s_{j+a}, 0 < a < r | 0 | a/r | a/r |
| TARGET | s_k | 1 | 1 | 1 |
| OVERSHOOT | s_{j+a}, r < a ≤ r + 3 | 0 | 1 (capped) | 0 |
| OFF_CHAIN | anything else, including far positions on the start cycle | 0 | 0 | 0 |

For the WRONG condition the categories run along the decoy chain instead (FOLLOW_STAY, FOLLOW_ADVANCE, FOLLOW_TARGET, FOLLOW_OVERSHOOT), plus PROMPT_TARGET (an override), TRUE_PATH_OTHER and OTHER.

**Scoring audit** (every rule is unit-tested in `tests/test_n12b.py`):
1. **Every one of the 40 candidates falls in exactly one category, and the probability mass over categories sums to 1.**
2. **Unconditional measures.** Every executed row counts in every denominator. Off-chain answers are never excluded. Q is never computed only over on-chain answers.
3. **No unintended rewards:**
   - Stay, backtrack and off-chain earn no credit, and none of them earns negative credit.
   - Far cycle positions (beyond s_{k+3}) are off-chain, so a full 40-cycle gives no free credit.
   - Overshoot is capped at the remaining r hops, never scores `target`, and never outranks TARGET on any primary measure.
   - Overshoot is credited in Q because the answer lies past every remaining hop. Its rate is reported separately, and **`progress_strict` (overshoot = 0) is a pre-registered sensitivity analysis.** If a primary progress verdict would differ under `progress_strict`, the report says so and attributes the difference to overshoot.
4. **Rates reported for every primary cell:** stay, advanced ≥ 1 correct hop (ADVANCE ∪ TARGET ∪ OVERSHOOT), target, overshoot, backtrack, off-chain. A shift from "stayed" to "went off-chain" is therefore always visible, even though both score Q = 0.
5. **Exact ties** go to the lowest-credit tied candidate and are flagged.
6. **Row status:**
   - EXEC_FAIL (missing or non-finite log-probs, an exception, a failed structural check): excluded and counted.
   - FORMAT_FLAG (candidate mass < 0.80): kept and flagged.

---

## 5. Primary analysis (`src/n12b/stats.py`, `tools/analyze_n12b.py`)

**Primary cell:** FULL, r = 2, both k values, all 384 families.
- r = 0 is a validity gate.
- r = 1 and r = 3 are secondary; they describe the shape across remaining-hop counts.

**Primary contrasts.** P3 − P1 and P5 − P3, each on `target` and on `progress`: **four tests**.
- They are never pooled into a 1→5 trend.
- Neither is a pure depth contrast: P3 is the reinforcement-learning operating point, while P1 and P5 lie outside it.

**Inference:**
- Unit: the family (the mean over its items of the within-item contrast; matched observations, since all P come from one forward).
- Sign-flip p (10,000 flips) and family percentile bootstrap 95% / 90% intervals (10,000 resamples), with fixed seeds.
- **Holm across the four superiority tests** (α = 0.05).
- **Equivalence:** TOST at ±0.10 via the 90% interval.

**Contrast-level verdicts** (always reported for each of the four):

| Verdict | Rule |
|---|---|
| MEANINGFUL_INCREASE / _DECREASE | Holm-significant, and \|estimate\| ≥ 0.10 |
| SMALL_NONZERO_INCREASE / _DECREASE | Holm-significant, and the 90% CI lies within (−0.10, 0.10) |
| INCREASE / DECREASE_UNCERTAIN_SIZE | Holm-significant, \|estimate\| < 0.10, and the 90% CI crosses ±0.10 |
| BOUNDED_NULL | not significant, and the 90% CI lies within (−0.10, 0.10) |
| INCONCLUSIVE | not significant, and not equivalent |

**Global verdict** (`stats.study_verdict`). Contrast-level conclusions are always preserved individually.

| Global verdict | Rule |
|---|---|
| **BOUNDED_NULL** | **All four** contrasts satisfy their equivalence criteria (BOUNDED_NULL or SMALL_NONZERO). Only this licenses a global "no practically meaningful depth effect" claim. Three equivalent contrasts plus one inconclusive contrast is *not* a bounded null |
| MEANINGFUL_EFFECT | At least one contrast is MEANINGFUL. The direction(s) are listed. It is flagged *incomplete* if any other contrast is INCONCLUSIVE |
| **MIXED** | No meaningful contrast, at least one resolved contrast (equivalent or significant), and at least one that is not equivalent. Some questions are answered and others are not, and the answered ones stand individually |
| **INCONCLUSIVE** | All four contrasts are INCONCLUSIVE: nothing established and nothing bounded |

**Key secondary: is P = 3 a privileged operating point?**
- The quadratic contrast P3 − (P1 + P5)/2 is tested on target and on progress, with Holm across the two.
- P = 3 is "privileged" for an outcome only if that contrast is significant and positive **and** the P5 − P3 95% CI lies below 0.

---

## 6. Secondary analyses (pre-specified; 95% CIs; unadjusted; no confirmatory claims)

- **(a) Outcome profile:** every condition × r × P (1–5), unconditional.
- **(b) Shape:** depth contrasts at r = 1 and r = 3; probability-weighted primary outcomes; the **`progress_strict` sensitivity**.
- **(c) Controls:**
  - STATE vs FULL (difference-in-differences);
  - WRONG (follow, override);
  - IRREL vs HEADER (difference-in-differences).
  - Decision rules for each competing explanation are as in v1 and are implemented in `analyze_n12b.py`. Controls qualify a primary claim; they never rescue or reverse one.
- **(d) Written-history moderation:** k = 4 (2 steps written) vs k = 8 (6 steps written) at r = 2.
- **(e) C2, self-generated prefixes:** source P × evaluation P, by r.
- **(f) Prediction revision and per-pass diagnostics.** These are **retained secondary diagnostics from the same forwards.**
  - For each adjacent and each primary P pair, item-level transitions are reported: incorrect→correct, correct→incorrect, net and gross change, any change of prediction, and full category-to-category transition counts.
  - KL divergence between consecutive exits, and the cosine similarity / norm of change of the last-position core state between passes.
  - Large gross revision with a small net change is reported as such. It is not a depth effect, and it is not evidence that depth does nothing.

---

## 7. Validity gates (before any verdict is interpreted)

| Gate | Threshold | If it fails |
|---|---|---|
| C0 (every session) | §2 table, every row | Stop; no C1/C2 in that session |
| Completeness of the primary cell | all 768 items × 5 P executed, after resumes | No primary verdict; reported as incomplete |
| Execution failures per P | ≤ 2% | That P is invalid |
| Median candidate mass (FULL) per P | ≥ 0.80 | That P is invalid |
| Copy control (FULL r = 0) per P | accuracy ≥ 0.90 | That P is invalid |
| C2 natural-end agreement | ≥ 0.95 | C2 is not interpretable |

If P = 1, 3 or 5 is invalid, no primary verdict is interpreted.

---

## 8. Outcome → claim map

All C1 claims are prefixed "**with externally supplied reasoning prefixes, on 40-box pointer chasing, at low effort, behaviourally (where the forced answer lands on the chain)**".

| Result | Claim |
|---|---|
| MEANINGFUL_INCREASE, P5 − P3 | Depth beyond the post-training point moves answers further along the chain past the supplied state. This is not shown to be internal traversal |
| MEANINGFUL_INCREASE, P3 − P1 only; P5 − P3 equivalent | The gain to P = 3 saturates at the operating point. The P = 1 → 3 step combines depth with the distribution shift at P = 1 |
| Privileged P = 3 | Behaviour peaks at the RL operating point and degrades beyond it |
| Global BOUNDED_NULL | Within ±0.10, depth changes neither target accuracy nor behavioural chain progress in either step. This is a bounded negative, specific to this task and prefix format |
| MIXED | Contrast-level conclusions are stated one by one. No global claim |
| INCONCLUSIVE | Neither established nor bounded |
| MEANINGFUL_DECREASE | Additional depth moves answers *back* or off the chain; the category profile shows where |
| C2 agrees / disagrees | Secondary: "extends / does not extend to the model's own pilot traces" |

**Claims that are never made from this study:**
- that the model internally traversed intermediate states;
- that internal and autoregressive computation cannot substitute in general;
- anything about other tasks, effort levels, untrained P or spontaneous trace length;
- any re-assessment of the closed pilot or calibration.

---

## 9. Power and equivalence simulations: assumptions and limits

**What the simulation assumes** (`tools/power_n12b.py`, `tools/power_n12b_size.py`):
- **Generative model:** a latent threshold model per item and P.
  - U_iP = √ρ·z_i + √(1−ρ)·ε_iP, with z_i = √ICC·b_f + √(1−ICC)·e_i.
  - Thresholds give ≥ 1 hop (rate 0.85), target, and overshoot (0.02).
  - Off-chain predictions at rate 0.05, independent across P.
- **Matched observations.** The same items appear at every P. The independent ε_iP produce **bidirectional prediction revisions**: items flip incorrect→correct *and* correct→incorrect between P, and in null scenarios the two directions cancel in aggregate. The mean revision rates are reported in the last two columns below.
  - Under the null, gross revision ranges from 9% (ρ = 0.9) to 48% (ρ = 0.1) of items, with net change 0.
  - At the smallest effect of interest (ρ = 0.3), about 17% of items gain and 7% lose between P1 and P3.
- **Family dependence:** ICC 0.3, with 0.7 as sensitivity. Two items (k = 4, 8) per family in the primary cell.
- **Cross-P dependence:** ρ ∈ {0.1, 0.3, 0.6, 0.9}. The archived pilot showed near-nesting from P3 to P5 and weak dependence from P1 to P3.
- **Inference:** exactly the pre-registered procedure (vectorized), cross-checked against `stats.py`: identical estimates, CI differences ≤ 0.004, p differences ≤ 0.005. 500 simulations per cell at n = 384 (1,000 at n = 128); Monte-Carlo SE ≤ 0.022.

**What it does not establish:**
- **Simulated power is conditional on these assumptions and is not a guarantee of experimental precision.**
- The model does not represent:
  - systematic format effects at untrained P;
  - non-latent error structures, such as answer-position biases;
  - correlated off-chain errors;
  - effects that differ between k = 4 and k = 8.
- Real between-family variance or cross-P discordance could be larger than assumed. The realized precision is whatever the 90% intervals of the actual data show, and the verdict rules use those intervals, not the simulated power.

**Sample-size decision** (rule stated before choosing; approved):
- Use the smallest n in {256, 384, 512} such that, at ρ = 0.3, the worst-case null (rate 0.50) gives BOUNDED_NULL ≥ 0.90 and each primary target contrast at +0.10 has rejection rate ≥ 0.80.
- 128 families failed; 384 is the smallest that passes.

| n families | Scenario | ρ | BOUNDED_NULL | MEANINGFUL_EFFECT | Rejection target P3−P1 / P5−P3 | Rejection progress P3−P1 / P5−P3 |
|---|---|---|---|---|---|---|
| 128 | null_mid_0.30 | 0.3 | 0.488 | 0.019 | 0.014 / 0.012 | 0.013 / 0.009 |
| 128 | null_mid_0.30 | 0.6 | 0.688 | 0.007 | 0.010 / 0.015 | 0.010 / 0.012 |
| 128 | null_max_var_0.50 | 0.3 | 0.370 | 0.020 | 0.014 / 0.012 | 0.014 / 0.014 |
| 128 | null_max_var_0.50 | 0.6 | 0.529 | 0.011 | 0.009 / 0.006 | 0.015 / 0.010 |
| 128 | sesoi_each_+0.10 | 0.3 | 0.000 | 0.810 | 0.801 / 0.658 | 0.434 / 0.402 |
| 128 | sesoi_each_+0.10 | 0.6 | 0.000 | 0.818 | 0.871 / 0.725 | 0.566 / 0.450 |
| 256 | null_mid_0.30 | 0.3 | 0.948 | 0.000 | 0.008 / 0.004 | 0.004 / 0.002 |
| 256 | null_max_var_0.50 | 0.3 | 0.862 | 0.002 | 0.002 / 0.008 | 0.006 / 0.008 |
| 256 | sesoi_target_+0.10 | 0.3 | 0.000 | 0.854 | 0.998 / 0.942 | 0.852 / 0.746 |
| 256 | sesoi_progress_+0.10 | 0.3 | 0.000 | 0.926 | 0.998 / 0.966 | 1.000 / 0.998 |
| 256 | null_mid_0.30 | 0.6 | 0.982 | 0.000 | 0.004 / 0.008 | 0.008 / 0.008 |
| 256 | null_max_var_0.50 | 0.6 | 0.950 | 0.000 | 0.002 / 0.006 | 0.002 / 0.008 |
| 256 | sesoi_target_+0.10 | 0.6 | 0.002 | 0.784 | 0.998 / 0.982 | 0.926 / 0.860 |
| 256 | sesoi_progress_+0.10 | 0.6 | 0.000 | 0.918 | 0.998 / 0.988 | 1.000 / 1.000 |
| 384 | null_mid_0.30 | 0.3 | 0.996 | 0.000 | 0.004 / 0.002 | 0.006 / 0.004 |
| 384 | null_max_var_0.50 | 0.3 | 0.986 | 0.000 | 0.000 / 0.010 | 0.012 / 0.006 |
| 384 | sesoi_target_+0.10 | 0.3 | 0.000 | 0.850 | 1.000 / 0.998 | 0.966 / 0.906 |
| 384 | sesoi_progress_+0.10 | 0.3 | 0.000 | 0.928 | 1.000 / 1.000 | 1.000 / 1.000 |
| 384 | null_mid_0.30 | 0.6 | 1.000 | 0.000 | 0.004 / 0.004 | 0.006 / 0.004 |
| 384 | null_max_var_0.50 | 0.6 | 0.994 | 0.000 | 0.006 / 0.010 | 0.006 / 0.006 |
| 384 | sesoi_target_+0.10 | 0.6 | 0.000 | 0.808 | 1.000 / 0.998 | 0.982 / 0.948 |
| 384 | sesoi_progress_+0.10 | 0.6 | 0.000 | 0.922 | 1.000 / 1.000 | 1.000 / 1.000 |
| 512 | null_mid_0.30 | 0.3 | 0.998 | 0.000 | 0.010 / 0.006 | 0.008 / 0.004 |
| 512 | null_max_var_0.50 | 0.3 | 0.998 | 0.000 | 0.010 / 0.006 | 0.006 / 0.006 |
| 512 | sesoi_target_+0.10 | 0.3 | 0.000 | 0.820 | 1.000 / 1.000 | 0.986 / 0.978 |
| 512 | sesoi_progress_+0.10 | 0.3 | 0.000 | 0.910 | 1.000 / 1.000 | 1.000 / 1.000 |
| 512 | null_mid_0.30 | 0.6 | 1.000 | 0.000 | 0.000 / 0.000 | 0.004 / 0.002 |
| 512 | null_max_var_0.50 | 0.6 | 1.000 | 0.000 | 0.000 / 0.004 | 0.000 / 0.008 |
| 512 | sesoi_target_+0.10 | 0.6 | 0.000 | 0.788 | 1.000 / 1.000 | 0.998 / 0.992 |
| 512 | sesoi_progress_+0.10 | 0.6 | 0.000 | 0.912 | 1.000 / 1.000 | 1.000 / 1.000 |

**Final design, n = 384** (`n12b/power_final.json`). In null scenarios, and for P5 − P3 under `P3_gain_only`, the rejection columns are type I error rates.

| Scenario (target rate P1/P3/P5) | ρ | BOUNDED_NULL | MEANINGFUL_EFFECT | MIXED | INCONCLUSIVE | Rejection rate target P3−P1 / P5−P3 | Rejection rate progress P3−P1 / P5−P3 | Privileged P3 (target) | Revisions P1→P3: gain / loss | Revisions P3→P5: gain / loss |
|---|---|---|---|---|---|---|---|---|---|---|
| null_low_0.10 (0.1/0.1/0.1) | 0.3 | 1.00 | 0.00 | 0.00 | 0.00 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 | 0.08 / 0.08 | 0.08 / 0.08 |
| null_low_0.10 (0.1/0.1/0.1) | 0.6 | 1.00 | 0.00 | 0.00 | 0.00 | 0.01 / 0.00 | 0.01 / 0.00 | 0.01 | 0.07 / 0.07 | 0.07 / 0.07 |
| null_low_0.10 (0.1/0.1/0.1) | 0.9 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.01 | 0.01 / 0.01 | 0.01 | 0.05 / 0.04 | 0.04 / 0.04 |
| null_mid_0.30 (0.3/0.3/0.3) | 0.3 | 1.00 | 0.00 | 0.00 | 0.00 | 0.01 / 0.01 | 0.02 / 0.01 | 0.00 | 0.18 / 0.18 | 0.18 / 0.18 |
| null_mid_0.30 (0.3/0.3/0.3) | 0.6 | 1.00 | 0.00 | 0.00 | 0.00 | 0.02 / 0.01 | 0.02 / 0.00 | 0.01 | 0.15 / 0.15 | 0.15 / 0.15 |
| null_mid_0.30 (0.3/0.3/0.3) | 0.9 | 1.00 | 0.00 | 0.00 | 0.00 | 0.01 / 0.01 | 0.01 / 0.03 | 0.01 | 0.08 / 0.08 | 0.08 / 0.08 |
| null_max_var_0.50 (0.5/0.5/0.5) | 0.3 | 0.99 | 0.00 | 0.01 | 0.00 | 0.01 / 0.01 | 0.00 / 0.01 | 0.01 | 0.21 / 0.21 | 0.21 / 0.22 |
| null_max_var_0.50 (0.5/0.5/0.5) | 0.6 | 0.99 | 0.00 | 0.01 | 0.00 | 0.02 / 0.02 | 0.01 / 0.02 | 0.01 | 0.17 / 0.17 | 0.17 / 0.17 |
| null_max_var_0.50 (0.5/0.5/0.5) | 0.9 | 1.00 | 0.00 | 0.00 | 0.00 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 | 0.10 / 0.10 | 0.10 / 0.10 |
| sesoi_each_+0.10 (0.1/0.2/0.3) | 0.3 | 0.00 | 0.84 | 0.16 | 0.00 | 1.00 / 0.99 | 0.97 / 0.91 | 0.00 | 0.17 / 0.07 | 0.22 / 0.12 |
| sesoi_each_+0.10 (0.1/0.2/0.3) | 0.6 | 0.00 | 0.81 | 0.19 | 0.00 | 1.00 / 1.00 | 0.98 / 0.97 | 0.00 | 0.15 / 0.05 | 0.19 / 0.09 |
| sesoi_each_+0.10 (0.1/0.2/0.3) | 0.9 | 0.00 | 0.81 | 0.19 | 0.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 | 0.12 / 0.02 | 0.14 / 0.04 |
| pilot_like_0.02_0.11_0.31 (0.02/0.11/0.31) | 0.3 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 / 1.00 | 0.97 / 1.00 | 0.00 | 0.10 / 0.02 | 0.26 / 0.06 |
| pilot_like_0.02_0.11_0.31 (0.02/0.11/0.31) | 0.6 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 / 1.00 | 0.99 / 1.00 | 0.00 | 0.10 / 0.01 | 0.24 / 0.04 |
| pilot_like_0.02_0.11_0.31 (0.02/0.11/0.31) | 0.9 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 | 0.10 / 0.01 | 0.22 / 0.02 |
| half_sesoi_each_+0.05 (0.1/0.15/0.2) | 0.3 | 0.79 | 0.00 | 0.21 | 0.00 | 0.79 / 0.65 | 0.37 / 0.33 | 0.00 | 0.13 / 0.07 | 0.15 / 0.10 |
| half_sesoi_each_+0.05 (0.1/0.15/0.2) | 0.6 | 0.86 | 0.00 | 0.13 | 0.00 | 0.82 / 0.74 | 0.48 / 0.44 | 0.00 | 0.11 / 0.06 | 0.13 / 0.08 |
| half_sesoi_each_+0.05 (0.1/0.15/0.2) | 0.9 | 0.96 | 0.00 | 0.04 | 0.00 | 0.97 / 0.93 | 0.69 / 0.62 | 0.00 | 0.08 / 0.03 | 0.09 / 0.04 |
| P3_gain_only (0.1/0.25/0.25) | 0.3 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 / 0.02 | 1.00 / 0.02 | 0.02 | 0.21 / 0.06 | 0.17 / 0.16 |
| P3_gain_only (0.1/0.25/0.25) | 0.6 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 / 0.03 | 1.00 / 0.03 | 0.03 | 0.20 / 0.04 | 0.13 / 0.13 |
| P3_gain_only (0.1/0.25/0.25) | 0.9 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 / 0.02 | 1.00 / 0.02 | 0.02 | 0.17 / 0.02 | 0.07 / 0.08 |
| P3_peak (0.05/0.25/0.1) | 0.3 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 | 0.23 / 0.03 | 0.06 / 0.21 |
| P3_peak (0.05/0.25/0.1) | 0.6 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 | 0.22 / 0.02 | 0.04 / 0.20 |
| P3_peak (0.05/0.25/0.1) | 0.9 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 | 0.21 / 0.01 | 0.02 / 0.17 |
| null_mid_0.30 (0.3/0.3/0.3) | 0.1 | 0.98 | 0.00 | 0.02 | 0.00 | 0.02 / 0.02 | 0.02 / 0.01 | 0.01 | 0.20 / 0.20 | 0.20 / 0.20 |
| null_max_var_0.50 (0.5/0.5/0.5) | 0.1 | 0.98 | 0.00 | 0.02 | 0.00 | 0.00 / 0.01 | 0.01 / 0.01 | 0.01 | 0.24 / 0.24 | 0.24 / 0.24 |
| sesoi_each_+0.10 (0.1/0.2/0.3) | 0.1 | 0.00 | 0.83 | 0.17 | 0.00 | 1.00 / 0.99 | 0.95 / 0.88 | 0.00 | 0.18 / 0.08 | 0.23 / 0.13 |
| half_sesoi_each_+0.05 (0.1/0.15/0.2) | 0.1 | 0.73 | 0.01 | 0.26 | 0.00 | 0.73 / 0.53 | 0.34 / 0.26 | 0.00 | 0.13 / 0.08 | 0.16 / 0.12 |
| null_max_var_0.50 (ICC 0.7) (0.5/0.5/0.5) | 0.3 | 0.99 | 0.00 | 0.01 | 0.00 | 0.01 / 0.01 | 0.01 / 0.02 | 0.01 | 0.21 / 0.21 | 0.21 / 0.22 |
| sesoi_each_+0.10 (ICC 0.7) (0.1/0.2/0.3) | 0.3 | 0.00 | 0.85 | 0.15 | 0.00 | 1.00 / 0.99 | 0.96 / 0.91 | 0.00 | 0.17 / 0.07 | 0.22 / 0.12 |

**Reading the table:**
- A true effect of half the smallest effect of interest (+0.05 per step) is classified as a global BOUNDED_NULL in 73–96% of simulations. This is by design: the effect is below practical significance.
- When such an effect is also detectable, the contrast-level verdict is SMALL_NONZERO rather than BOUNDED_NULL, so a small real effect is not reported as zero.
- At exactly the smallest effect of interest, the MEANINGFUL label (which needs the point estimate ≥ 0.10) is reached in about 80–85% of simulations at the global level; otherwise the result is MIXED. Detection, meaning the rejection rate, is the power quantity.

---

## 10. Execution, persistence, interruption recovery and budget

**Execution counts (one complete session):**

| Arm | Forward passes | Item × P observations |
|---|---|---|
| C0: 84 val × (1 shared + 5 direct) + 48 determinism repeats + 72 archived shared | 624 (+ 5 structural checks at P switches) | gate only |
| C1: 3,584 items (2,560 factorial + 1,024 supplement), one shared forward each | 3,584 | 17,920 (primary cell: 768 items, 3,840) |
| C2: 723 self-generated cuts | 723 | 3,615 |
| **Total** | **4,931** | **21,535** |

**Order:** C0 → C1 → C2. Within C1, the primary cell and the copy control (1,536 items) come first (`execution_order`), then the factorial in file order.

**Integrity: infrastructure cannot silently alter scientific behaviour.**
- Before any model work, the runner hashes each frozen file it uses and compares it with the manifest. On the VM the manifest status must be FROZEN. These files are the runner itself, the stimuli, the acceptance criteria, the shared forward, `bench.py`, the diagnostic stimuli, and the requirements, including the flat copy actually installed.
- It also checks transformers == 5.24.0 and torch 2.9.1.*.
- It checks the downloaded tokenizer hash.
- The provisioning script builds the VM bundle with `git archive` **from the tag `n12b-v1-manifest`**, not from the working tree, and refuses to run if the tag is missing.
- Infrastructure changes (startup, provisioning, supervisor) are committed separately after the tag and are excluded from the scientific manifest. Any effect they had on frozen files would fail the integrity check.

**Atomic boundary and persistence:**
- The atomic unit is **one item**: its five per-P readouts are one JSONL line (`item_id`, `prompt_sha256`, `session`, `rows`).
- Lines are appended in blocks of 64 items, flushed, fsynced and uploaded to the run's bucket after every block.
- A completed observation is a persisted line. An interruption loses at most the in-flight block, which was never persisted and is recomputed.

**Resume (only after a Spot preemption):**
- The previous session's raw files and results.json are uploaded to the new run's `resume/`.
- A resumed line is accepted only if all of the following hold:
  - the previous session passed C0;
  - the manifest, stimuli and software versions match;
  - the line parses and its item exists with the same `prompt_sha256`;
  - it has exactly P = 1…5, from an included session.
- Exact duplicates are dropped and counted. **Conflicting duplicates are fatal.** Partial lines are dropped and recomputed.
- Accepted lines are never recomputed. C0 is always rerun.
- The analysis independently rejects duplicate, hash-mismatched or incomplete records.
- Tested offline (`tests/test_n12b_runner_resume.py`), with 6 accepted, 1 duplicate dropped, 1 partial dropped, 4 recomputed. The recomputed readouts are identical to the originals, and conflicting-duplicate and no-C0 resumes are both refused.

**Interruption-recovery policy:**
1. A retry happens only when the VM vanishes without a status marker, i.e. a Spot preemption, which is confirmed afterwards from the audit log.
2. Software or environment failures, a C0 failure (exit 3), a deadline stop and integrity failures are **never** retried.
3. **At most one retry.** It is allowed only if the cumulative upper-bound cost so far plus the retry's worst-case cost (C0 + the remaining items + overhead, at $1.77/h and 2× expected time) stays within the $5 ceiling less $0.10 for storage and egress. The retry's maximum run time is set to fit that remainder.
4. The retry uses the same tagged bundle and a new session, reruns C0, and resumes C1/C2 by the rules above.
5. If the second session is also interrupted, or the budget does not allow a retry, execution stops. If the primary cell is incomplete, there is no primary verdict, and the owner is consulted.

**Budget** (`n12b/cost_projection.json`; built token counts × measured throughput):
- One session: **$1.53 expected; $4.13 worst** (2× time at $1.762/h; 66.8 GPU-minutes expected plus 420 s overhead).
- The hard cap per launch is `--max-run-duration` 150 min, a worst-case VM cost of $4.43 at $1.77/h. It is backed by an OS watchdog and the runner's deadline guards.
- Storage and egress: well under $0.05 (about 20 MB of outputs, a bucket that expires after 3 days).
- Ceiling: $5 inclusive of everything. The supervisor's ledger guard enforces it, using conservative upper-bound pricing.
- Zones: us-east1 and us-west1 Spot only.

**Launch readiness:** see the infrastructure commit and `n12b/LAUNCH-READINESS.md`.

---

## 11. Bibliography

`design/REFERENCES-12b.bib`, reviewed 2026-11-25 (flags as in v1).
