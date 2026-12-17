"""Note 12b pre-registered inference. Pure, standard library only.

Unit of resampling: the FAMILY (one random permutation and listing; its k=4 and k=8 items share the listing).
Observations are matched: every item is scored at P = 1..5 from the same shared forward, so contrasts are
within-item, then averaged within family.

  family_diffs   family-level mean of (y[P_a] - y[P_b]) over that family's items in the cell
  sign_flip_p    two-sided Monte-Carlo sign-flip test of mean = 0 (10,000 flips, fixed seed)
  boot_ci        family-cluster percentile bootstrap (10,000 resamples, fixed seed): 95% and 90% intervals
  holm           Holm step-down adjusted p-values
  classify       pre-registered verdict for one contrast against the smallest effect of interest (SESOI = 0.10)
"""
from __future__ import annotations

import random
import statistics as st

SESOI = 0.10
ALPHA = 0.05
N_BOOT = 10_000
N_FLIP = 10_000


def family_diffs(rows: list, outcome: str, pa: int, pb: int, weights: dict | None = None) -> list:
    """rows: dicts with family_id, item_id, P, and the outcome field (EXEC_FAIL rows already removed).
    Items missing either P are dropped (and must be counted by the caller). weights: optional contrast
    weights {P: w} (overrides pa/pb), e.g. {3: 1, 1: -0.5, 5: -0.5}."""
    w = weights or {pa: 1.0, pb: -1.0}
    by_item = {}
    for r in rows:
        if r["P"] in w and r.get(outcome) is not None:
            by_item.setdefault((r["family_id"], r["item_id"]), {})[r["P"]] = r[outcome]
    fam = {}
    for (f, _), ys in by_item.items():
        if all(p in ys for p in w):
            fam.setdefault(f, []).append(sum(w[p] * ys[p] for p in w))
    return [st.mean(v) for _, v in sorted(fam.items())]


def sign_flip_p(d: list, n=N_FLIP, seed=12) -> float:
    rng = random.Random(seed)
    obs = abs(sum(d))
    hits = 0
    for _ in range(n):
        s = sum(x if rng.random() < 0.5 else -x for x in d)
        if abs(s) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (n + 1)


def boot_ci(d: list, n=N_BOOT, seed=13) -> dict:
    rng = random.Random(seed)
    m = len(d)
    means = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))

    def q(p):
        return means[min(n - 1, max(0, int(round(p * (n - 1)))))]
    return {"ci95": (q(0.025), q(0.975)), "ci90": (q(0.05), q(0.95))}


def holm(ps: dict) -> dict:
    order = sorted(ps, key=ps.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * ps[k]))
        out[k] = running
    return out


def classify(est: float, ci90: tuple, p_adj: float, sesoi=SESOI, alpha=ALPHA) -> str:
    """Pre-registered verdict for one contrast.
      MEANINGFUL_INCREASE / MEANINGFUL_DECREASE : significant (adjusted) and |estimate| >= SESOI
      SMALL_NONZERO_INCREASE / _DECREASE        : significant and the 90% CI lies inside (-SESOI, +SESOI)
      INCREASE_UNCERTAIN_SIZE / DECREASE_...    : significant, |estimate| < SESOI, 90% CI crosses +-SESOI
      BOUNDED_NULL                              : not significant and 90% CI inside (-SESOI, +SESOI) (TOST)
      INCONCLUSIVE                              : not significant and not equivalent
    """
    equiv = -sesoi < ci90[0] and ci90[1] < sesoi
    if p_adj < alpha:
        d = "INCREASE" if est > 0 else "DECREASE"
        if abs(est) >= sesoi:
            return f"MEANINGFUL_{d}"
        return f"SMALL_NONZERO_{d}" if equiv else f"{d}_UNCERTAIN_SIZE"
    return "BOUNDED_NULL" if equiv else "INCONCLUSIVE"


def contrast(rows, outcome, pa=None, pb=None, weights=None) -> dict:
    d = family_diffs(rows, outcome, pa, pb, weights)
    if len(d) < 2:
        return {"n_families": len(d), "estimate": None}
    b = boot_ci(d)
    return {"n_families": len(d), "estimate": st.mean(d), "p": sign_flip_p(d), **b}


EQUIV = ("BOUNDED_NULL", "SMALL_NONZERO_INCREASE", "SMALL_NONZERO_DECREASE")


def study_verdict(verdicts: dict) -> dict:
    """Global verdict over the four primary contrasts. Contrast-level verdicts are always preserved.
      BOUNDED_NULL       all four contrasts satisfy their equivalence criterion (90% CI inside +-SESOI).
                         Only this label licenses a global "no practically meaningful depth effect" claim.
      MEANINGFUL_EFFECT  at least one contrast is MEANINGFUL_INCREASE/DECREASE (directions listed in `meaningful`);
                         `complete` is False when any other contrast is INCONCLUSIVE.
      MIXED              no meaningful contrast, at least one resolved contrast (equivalent or significant), and at
                         least one contrast that is not equivalent: some questions answered, others not.
      INCONCLUSIVE       every contrast is INCONCLUSIVE: nothing established, nothing bounded.
    """
    v = verdicts
    meaningful = {k: x for k, x in v.items() if x.startswith("MEANINGFUL")}
    if all(x in EQUIV for x in v.values()):
        label = "BOUNDED_NULL"
    elif meaningful:
        label = "MEANINGFUL_EFFECT"
    elif all(x == "INCONCLUSIVE" for x in v.values()):
        label = "INCONCLUSIVE"
    else:
        label = "MIXED"
    return {"label": label, "contrasts": dict(v), "meaningful": meaningful,
            "equivalent": sorted(k for k, x in v.items() if x in EQUIV),
            "inconclusive": sorted(k for k, x in v.items() if x == "INCONCLUSIVE"),
            "complete": not any(x == "INCONCLUSIVE" for x in v.values())}


PRIMARY = [("target", 3, 1), ("target", 5, 3), ("progress", 3, 1), ("progress", 5, 3)]
QUAD = {3: 1.0, 1: -0.5, 5: -0.5}


def primary_analysis(rows_full_r2: list) -> dict:
    """rows_full_r2: scored rows of condition FULL, r = 2 (status OK or FORMAT_FLAG), P in 1..5."""
    res = {f"{o}|P{a}-P{b}": contrast(rows_full_r2, o, a, b) for o, a, b in PRIMARY}
    adj = holm({k: v["p"] for k, v in res.items()})
    for k, v in res.items():
        v["p_holm"] = adj[k]
        v["verdict"] = classify(v["estimate"], v["ci90"], adj[k])
    study = study_verdict({k: v["verdict"] for k, v in res.items()})
    # key secondary: privileged P=3 operating point (Holm across the two outcomes)
    quad = {o: contrast(rows_full_r2, o, weights=QUAD) for o in ("target", "progress")}
    qadj = holm({o: v["p"] for o, v in quad.items()})
    for o, v in quad.items():
        v["p_holm"] = qadj[o]
        p53 = res[f"{o}|P5-P3"]
        v["privileged_P3"] = bool(qadj[o] < ALPHA and v["estimate"] > 0 and p53["ci95"][1] < 0)
        v["verdict"] = classify(v["estimate"], v["ci90"], qadj[o])
    return {"primary": res, "study_verdict": study["label"], "study_detail": study, "privileged_P3": quad}
