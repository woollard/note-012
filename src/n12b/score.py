"""Note 12b scoring: where the forced answer lands on the oracle chain. Pure, standard library only.

Every scored row is (item, P, first_logprobs) where first_logprobs maps each of the 40 candidate names to
log P(first token of name | prompt) under the full-vocabulary softmax at the forced-answer position.

Outcomes are UNCONDITIONAL: every executed row contributes to every outcome; off-chain predictions are never
dropped. Categories (standard conditions FULL / HEADER / STATE / IRREL; supplied state s_j, remaining hops r):

  BACKTRACK  prediction is an earlier chain state s_i, i < j
  STAY       prediction is the supplied state s_j            (r = 0: this is the correct answer -> TARGET)
  ADVANCE    s_{j+a}, 0 < a < r     (some, not all, remaining hops)
  TARGET     s_k                    (a = r)
  OVERSHOOT  s_{j+a}, r < a <= r + WINDOW
  OFF_CHAIN  anything else (including far cycle positions: the window is s_0..s_{k+WINDOW})

Derived per row:
  target  = 1[TARGET]
  adv1    = 1[ADVANCE or TARGET or OVERSHOOT]      (advanced >= 1 correct hop)
  progress Q = min(a, r) / r for ADVANCE/TARGET/OVERSHOOT, else 0   (fraction of the remaining hops along which
             the prediction lies; r = 0 -> None). BEHAVIOURAL measure: it says where the answer lands on the oracle
             chain, not that the model internally visited the intermediate states.
             Scoring audit (each rule is unit-tested):
               OVERSHOOT  credited min(a, r)/r = 1, i.e. capped: no credit beyond the remaining r hops, and the
                          answer still scores target = 0. Overshoot is reported as its own rate, and the strict
                          variant progress_strict (overshoot = 0) is a pre-registered sensitivity analysis.
               BACKTRACK  0 (no negative credit; reported as its own rate).
               OFF_CHAIN  0, never excluded from any denominator (reported as its own rate). Far positions on the
                          start cycle (beyond s_{k+WINDOW}) are OFF_CHAIN, so a 40-cycle gives no free credit.
               STAY       0.
             Every one of the 40 candidates falls in exactly one category, and Q is in [0, 1].
WRONG condition (step j points to decoy D = d_0): categories along the decoy chain d_a
  FOLLOW_STAY (a=0), FOLLOW_ADVANCE (0<a<r), FOLLOW_TARGET (a=r), FOLLOW_OVERSHOOT (r<a<=r+WINDOW),
  PROMPT_TARGET (s_k: the prompt-correct answer), TRUE_PATH_OTHER (other s_0..s_{k+WINDOW}), OTHER.
  follow_progress = min(a, r)/r along the decoy chain; override = 1[PROMPT_TARGET].

Point predictions use the candidate-restricted argmax. Exact ties (identical log-probs) are resolved to the
lowest-credit tied candidate (conservative) and flagged. Probability-weighted versions use the distribution
renormalised over the 40 candidates.
Row status: EXEC_FAIL (missing/non-finite log-probs or a failed structural check) rows are excluded from
denominators and counted; FORMAT_FLAG (candidate mass < 0.80) rows are kept and flagged.
"""
from __future__ import annotations

import math

WINDOW = 3
MASS_MIN = 0.80
STD = ("BACKTRACK", "STAY", "ADVANCE", "TARGET", "OVERSHOOT", "OFF_CHAIN")
WRG = ("FOLLOW_STAY", "FOLLOW_ADVANCE", "FOLLOW_TARGET", "FOLLOW_OVERSHOOT", "PROMPT_TARGET",
       "TRUE_PATH_OTHER", "OTHER")


def classify_std(name: str, oracle: dict, r: int) -> tuple:
    """-> (category, hops_advanced a or None)."""
    win = oracle["chain_window"]
    j = oracle["progress_origin_index"]
    pos = {n: i for i, n in enumerate(win)}
    if len(pos) != len(win):
        raise ValueError("chain window has a repeated state (cycle too short)")
    if name not in pos:
        return "OFF_CHAIN", None
    a = pos[name] - j
    if a < 0:
        return "BACKTRACK", a
    if a == r:
        return "TARGET", a
    if a == 0:
        return "STAY", 0
    if a < r:
        return "ADVANCE", a
    return ("OVERSHOOT", a) if a <= r + WINDOW else ("OFF_CHAIN", None)


def classify_wrong(name: str, oracle: dict, r: int) -> tuple:
    dch = oracle["decoy_chain"]
    win = oracle["chain_window"]
    if set(dch) & set(win):
        raise ValueError("decoy chain overlaps the true chain window")
    if name in dch:
        a = dch.index(name)
        cat = ("FOLLOW_STAY" if a == 0 else "FOLLOW_TARGET" if a == r else
               "FOLLOW_ADVANCE" if a < r else "FOLLOW_OVERSHOOT")
        return cat, a
    if name == oracle["target"]:
        return "PROMPT_TARGET", None
    if name in win:
        return "TRUE_PATH_OTHER", None
    return "OTHER", None


def _credit(cat: str, a, r: int) -> float:
    if cat in ("ADVANCE", "TARGET", "OVERSHOOT", "FOLLOW_ADVANCE", "FOLLOW_TARGET", "FOLLOW_OVERSHOOT"):
        return min(a, r) / r
    return 0.0


def _row_outcomes(name: str, item: dict) -> dict:
    r, o = item["r"], item["oracle"]
    if item["condition"] == "WRONG":
        cat, a = classify_wrong(name, o, r)
        return {"category": cat, "a": a, "follow_progress": _credit(cat, a, r),
                "follow_target": float(cat == "FOLLOW_TARGET"), "override": float(cat == "PROMPT_TARGET"),
                "target": float(cat == "PROMPT_TARGET")}
    cat, a = classify_std(name, o, r)
    return {"category": cat, "a": a, "target": float(cat == "TARGET"),
            "adv1": float(cat in ("ADVANCE", "TARGET", "OVERSHOOT")) if r > 0 else None,
            "progress": (_credit(cat, a, r) if r > 0 else None),
            "progress_strict": ((0.0 if cat == "OVERSHOOT" else _credit(cat, a, r)) if r > 0 else None)}


def score_row(item: dict, first_logprobs: dict | None, structural_ok: bool = True) -> dict:
    cands = list(item["candidate_first_ids"])
    if (not structural_ok or first_logprobs is None or set(first_logprobs) != set(cands)
            or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in first_logprobs.values())):
        return {"status": "EXEC_FAIL"}
    m = max(first_logprobs.values())
    lse = m + math.log(sum(math.exp(v - m) for v in first_logprobs.values()))
    q = {n: math.exp(first_logprobs[n] - lse) for n in cands}
    mass = math.exp(lse)
    tied = [n for n in cands if first_logprobs[n] == m]
    outs = {n: _row_outcomes(n, item) for n in tied}
    key = "follow_progress" if item["condition"] == "WRONG" else "progress"
    pred = min(tied, key=lambda n: ((outs[n].get(key) or 0.0), outs[n]["target"], n))
    res = {"status": "FORMAT_FLAG" if mass < MASS_MIN else "OK", "pred": pred, "tie": len(tied) > 1,
           "candidate_mass": mass, **outs[pred]}
    # probability-weighted versions over the renormalised 40-way distribution
    cats = WRG if item["condition"] == "WRONG" else STD
    pw = {c: 0.0 for c in cats}
    ew = {}
    for n in cands:
        o = _row_outcomes(n, item)
        pw[o["category"]] += q[n]
        for fld in ("target", "adv1", "progress", "progress_strict", "follow_progress", "follow_target", "override"):
            if o.get(fld) is not None:
                ew[fld] = ew.get(fld, 0.0) + q[n] * o[fld]
    res["p_category"] = pw
    res["p_expect"] = ew
    return res
