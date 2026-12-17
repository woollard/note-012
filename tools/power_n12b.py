"""Power and equivalence simulation for the Note 12b primary analysis (pre-registered procedure, vectorized).

  .venv-bench/bin/python -I tools/power_n12b.py > n12b/power_simulation.json

Generative model (per family f, item i in {k=4, k=8}, loop count P in {1,3,5}), FULL condition, r = 2:
  z_i    = sqrt(icc) * b_f + sqrt(1 - icc) * e_i                     family dependence (b, e ~ N(0,1))
  U_iP   = sqrt(rho) * z_i + sqrt(1 - rho) * eps_iP                  matched observations: same item at every P
  off_iP ~ Bernoulli(p_off)                                          off-chain prediction (independent)
  hops   : U > c1_P -> >= 1 hop ; U > c2_P -> target ; U > c3 -> overshoot (rate p_over)
  target = 1[not off, c2_P < U <= c3] ;  progress Q = (1[U > c1_P] + 1[U > c2_P]) / 2 if not off else 0
Thresholds are set so the marginal target rate at P equals the scenario value; >= 1-hop rate 0.85 at every P.
rho spans the cross-P dependence seen in archived pilot data (P3->P5 nearly nested; P1->P3 weakly related).

Inference = the pre-registered procedure in src/n12b/stats.py (family means of within-item contrasts; sign-flip
p, 10,000 flips; family percentile bootstrap, 10,000 resamples; Holm over the 4 primary tests; TOST at +-0.10;
verdict rules; privileged-P3 rule), re-implemented with numpy and cross-checked against stats.py (block
"crosscheck").
"""
import json
import os
import sys

import numpy as np
from statistics import NormalDist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from n12b import stats  # noqa: E402

PHI_INV = NormalDist().inv_cdf
SESOI, ALPHA, NB = 0.10, 0.05, 10_000
N_SIM = int(os.environ.get("N_SIM", "1000"))
N_FAM = int(os.environ.get("N_FAM", "128"))


def thresholds(rate_target, adv1=0.85, p_off=0.05, p_over=0.02):
    keep = 1 - p_off
    c2 = PHI_INV(1 - (rate_target + p_over) / keep)
    c3 = PHI_INV(1 - p_over / keep)
    c1 = PHI_INV(1 - max(adv1, rate_target + p_over + 0.01) / keep)
    return c1, c2, c3


def simulate(rng, n_fam, rates, rho, icc, p_off=0.05):
    n = n_fam * 2
    b = np.repeat(rng.standard_normal(n_fam), 2)
    z = np.sqrt(icc) * b + np.sqrt(1 - icc) * rng.standard_normal(n)
    out = {}
    for P, t in rates.items():
        c1, c2, c3 = thresholds(t, p_off=p_off)
        U = np.sqrt(rho) * z + np.sqrt(1 - rho) * rng.standard_normal(n)
        on = rng.random(n) >= p_off
        out[("target", P)] = (on & (U > c2) & (U <= c3)).astype(float)
        out[("progress", P)] = on * (0.5 * (U > c1) + 0.5 * (U > c2))
    return out


class Infer:
    def __init__(self, n_fam, seed=99):
        r = np.random.default_rng(seed)
        self.idx = r.integers(0, n_fam, size=(NB, n_fam))
        self.sgn = r.choice([-1.0, 1.0], size=(NB, n_fam))

    def contrast(self, d):
        est = d.mean()
        means = np.sort(d[self.idx].mean(1))
        q = lambda p: means[min(NB - 1, max(0, int(round(p * (NB - 1)))))]  # noqa: E731
        p = ((np.abs(self.sgn @ d) >= abs(d.sum()) - 1e-12).sum() + 1) / (NB + 1)
        return est, (q(0.025), q(0.975)), (q(0.05), q(0.95)), p


def fam_mean(x):
    return x.reshape(-1, 2).mean(1)


def transitions(sim):
    """Item-level prediction revisions on `target` between the two P of each primary contrast: rates of
    incorrect->correct (gain) and correct->incorrect (loss); net = gain - loss, gross = gain + loss."""
    out = {}
    for a, b in ((3, 1), (5, 3)):
        ya, yb = sim[("target", a)], sim[("target", b)]
        gain, loss = float(((ya == 1) & (yb == 0)).mean()), float(((ya == 0) & (yb == 1)).mean())
        out[f"P{a}-P{b}"] = (gain, loss)
    return out


def analyse(sim, inf):
    res = {}
    for o, a, b in stats.PRIMARY:
        res[f"{o}|P{a}-P{b}"] = inf.contrast(fam_mean(sim[(o, a)] - sim[(o, b)]))
    adj = stats.holm({k: v[3] for k, v in res.items()})
    verdicts = {k: stats.classify(v[0], v[2], adj[k]) for k, v in res.items()}
    study = stats.study_verdict(verdicts)["label"]
    quad = {}
    for o in ("target", "progress"):
        quad[o] = inf.contrast(fam_mean(sim[(o, 3)] - 0.5 * sim[(o, 1)] - 0.5 * sim[(o, 5)]))
    qadj = stats.holm({o: v[3] for o, v in quad.items()})
    priv = {o: bool(qadj[o] < ALPHA and quad[o][0] > 0 and res[f"{o}|P5-P3"][1][1] < 0) for o in quad}
    return verdicts, study, priv, {k: (v[0], adj[k]) for k, v in res.items()}


SCENARIOS = {
    "null_low_0.10": {1: 0.10, 3: 0.10, 5: 0.10},
    "null_mid_0.30": {1: 0.30, 3: 0.30, 5: 0.30},
    "null_max_var_0.50": {1: 0.50, 3: 0.50, 5: 0.50},
    "sesoi_each_+0.10": {1: 0.10, 3: 0.20, 5: 0.30},
    "pilot_like_0.02_0.11_0.31": {1: 0.02, 3: 0.11, 5: 0.31},
    "half_sesoi_each_+0.05": {1: 0.10, 3: 0.15, 5: 0.20},
    "P3_gain_only": {1: 0.10, 3: 0.25, 5: 0.25},
    "P3_peak": {1: 0.05, 3: 0.25, 5: 0.10},
}
RHOS = (0.3, 0.6, 0.9)
ICC = 0.3


def run(name, rates, rho, icc=ICC, n_fam=None, n_sim=N_SIM, seed=0):
    n_fam = n_fam or N_FAM
    rng = np.random.default_rng([seed, int(rho * 100), n_fam] + [int(v * 100) for v in rates.values()])
    inf = Infer(n_fam)
    tally = {"study": {}, "contrast": {}, "privileged_P3": {"target": 0, "progress": 0}, "superiority_holm": {},
             "trans": {}}
    for _ in range(n_sim):
        sim = simulate(rng, n_fam, rates, rho, icc)
        for k, (g, l) in transitions(sim).items():
            t = tally["trans"].setdefault(k, [0.0, 0.0])
            t[0] += g / n_sim
            t[1] += l / n_sim
        v, study, priv, est = analyse(sim, inf)
        tally["study"][study] = tally["study"].get(study, 0) + 1
        for k, vv in v.items():
            d = tally["contrast"].setdefault(k, {})
            d[vv] = d.get(vv, 0) + 1
            tally["superiority_holm"][k] = tally["superiority_holm"].get(k, 0) + (est[k][1] < ALPHA)
        for o in priv:
            tally["privileged_P3"][o] += priv[o]
    f = lambda c: round(c / n_sim, 3)  # noqa: E731
    return {"scenario": name, "rates": rates, "rho": rho, "icc": icc, "n_families": n_fam, "n_sim": n_sim,
            "study_verdict": {k: f(c) for k, c in sorted(tally["study"].items())},
            "contrast_verdicts": {k: {kk: f(c) for kk, c in sorted(d.items())} for k, d in tally["contrast"].items()},
            "superiority_power_holm": {k: f(c) for k, c in tally["superiority_holm"].items()},
            "privileged_P3_detected": {k: f(c) for k, c in tally["privileged_P3"].items()},
            "target_revisions_mean": {k: {"incorrect_to_correct": round(g, 3), "correct_to_incorrect": round(l, 3),
                                          "net": round(g - l, 3), "gross": round(g + l, 3)}
                                      for k, (g, l) in tally["trans"].items()}}


def crosscheck(n_check=3):
    """numpy replica vs stats.py on the same simulated datasets."""
    rng = np.random.default_rng(5)
    out = []
    for s in range(n_check):
        sim = simulate(rng, 128, SCENARIOS["sesoi_each_+0.10"], 0.6, ICC)
        rows = []
        for i in range(256):
            for P in (1, 3, 5):
                rows.append({"family_id": f"f{i // 2:03d}", "item_id": f"i{i}", "P": P,
                             "target": float(sim[("target", P)][i]), "progress": float(sim[("progress", P)][i])})
        ref = stats.primary_analysis(rows)["primary"]
        mine = Infer(128).contrast
        for o, a, b in stats.PRIMARY:
            k = f"{o}|P{a}-P{b}"
            e, c95, c90, p = mine(fam_mean(sim[(o, a)] - sim[(o, b)]))
            r = ref[k]
            out.append({"dataset": s, "contrast": k, "est_diff": abs(e - r["estimate"]),
                        "ci95_diff": max(abs(c95[0] - r["ci95"][0]), abs(c95[1] - r["ci95"][1])),
                        "p_diff": abs(p - r["p"])})
    return {"max_est_diff": max(x["est_diff"] for x in out), "max_ci95_diff": max(x["ci95_diff"] for x in out),
            "max_p_diff": max(x["p_diff"] for x in out), "n": len(out)}


def main():
    res = {"model": __doc__.split("Generative model")[1].split("Inference")[0].strip(),
           "crosscheck_vs_stats_py": crosscheck(), "grid": []}
    for name, rates in SCENARIOS.items():
        for rho in RHOS:
            res["grid"].append(run(name, rates, rho))
    # sample-size sensitivity at the hardest null and at the SESOI
    res["n_families_primary"] = N_FAM
    if os.environ.get("SKIP_N_SENS"):
        res["n_sensitivity"] = "see n12b/power_size_search.json"
    else:
        res["n_sensitivity"] = [run(nm, SCENARIOS[nm], 0.3, n_fam=n) for nm in ("null_max_var_0.50", "sesoi_each_+0.10")
                                for n in (96, 128, 192)]
    res["high_churn_rho_0.1"] = [run(nm, SCENARIOS[nm], 0.1) for nm in
                                  ("null_mid_0.30", "null_max_var_0.50", "sesoi_each_+0.10", "half_sesoi_each_+0.05")]
    res["icc_sensitivity"] = [run(nm, SCENARIOS[nm], 0.3, icc=0.7) for nm in ("null_max_var_0.50", "sesoi_each_+0.10")]
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
