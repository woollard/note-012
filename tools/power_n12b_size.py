"""Sample-size search for the Note 12b primary cell (uses the generative model and procedure of power_n12b.py).
  N_SIM=500 .venv-bench/bin/python -I tools/power_n12b_size.py > n12b/power_size_search.json
Adds a progress-SESOI scenario in which the >=1-hop rate and the target rate both rise by 0.10 per step
(so the progress contrast itself equals the SESOI).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import power_n12b as pw  # noqa: E402

N = int(os.environ.get("N_SIM", "500"))


def simulate_q(rng, n_fam, rates, rho, icc, adv):
    n = n_fam * 2
    b = np.repeat(rng.standard_normal(n_fam), 2)
    z = np.sqrt(icc) * b + np.sqrt(1 - icc) * rng.standard_normal(n)
    out = {}
    for P, t in rates.items():
        keep = 0.95
        c2 = pw.PHI_INV(1 - (t + 0.02) / keep); c3 = pw.PHI_INV(1 - 0.02 / keep); c1 = pw.PHI_INV(1 - adv[P] / keep)
        U = np.sqrt(rho) * z + np.sqrt(1 - rho) * rng.standard_normal(n)
        on = rng.random(n) >= 0.05
        out[("target", P)] = (on & (U > c2) & (U <= c3)).astype(float)
        out[("progress", P)] = on * (0.5 * (U > c1) + 0.5 * (U > c2))
    return out


def run(name, rates, rho, n_fam, adv=None):
    rng = np.random.default_rng([11, int(rho * 100), n_fam])
    inf = pw.Infer(n_fam)
    st, sup = {}, {}
    for _ in range(N):
        sim = simulate_q(rng, n_fam, rates, rho, pw.ICC, adv) if adv else pw.simulate(rng, n_fam, rates, rho, pw.ICC)
        v, study, priv, est = pw.analyse(sim, inf)
        st[study] = st.get(study, 0) + 1  # labels from stats.study_verdict
        for k in est:
            sup[k] = sup.get(k, 0) + (est[k][1] < pw.ALPHA and est[k][0] > 0)
    return {"scenario": name, "rho": rho, "n_families": n_fam, "n_sim": N,
            "study_verdict": {k: round(c / N, 3) for k, c in sorted(st.items())},
            "superiority_power_holm": {k: round(c / N, 3) for k, c in sup.items()}}


out = []
for n in (256, 384, 512):
    for rho in (0.3, 0.6):
        out.append(run("null_mid_0.30", pw.SCENARIOS["null_mid_0.30"], rho, n))
        out.append(run("null_max_var_0.50", pw.SCENARIOS["null_max_var_0.50"], rho, n))
        out.append(run("sesoi_target_+0.10", pw.SCENARIOS["sesoi_each_+0.10"], rho, n))
        out.append(run("sesoi_progress_+0.10", {1: 0.10, 3: 0.20, 5: 0.30}, rho, n, adv={1: 0.60, 3: 0.70, 5: 0.80}))
print(json.dumps(out, indent=1))
