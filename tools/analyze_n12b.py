"""Pre-registered Note 12b analysis (Design C). Standard library only.

  python3 -I tools/analyze_n12b.py RUN_DIR [--stimuli n12b/n12b_stimuli.json] > RUN_DIR/ANALYSIS.json

Reads RUN_DIR/{results.json, raw_c0.jsonl, raw_c1.jsonl, raw_c2.jsonl}. Order of reporting is fixed:
  1 validity gates (C0 acceptance; execution failures; candidate mass; copy control; natural-end agreement)
  2 PRIMARY: FULL, r = 2 -> target and progress, P3-P1 and P5-P3 (Holm over 4), verdicts, study verdict,
    privileged-P3 assessment (key secondary)
  3 SECONDARY (pre-specified, unadjusted 95% CIs, no confirmatory claims):
    a  outcome profile: category rates (stay / >=1 hop / target / overshoot / backtrack / off-chain), every
       condition x r x P, unconditional
    b  depth contrasts at r = 1 and r = 3 (FULL), and probability-weighted versions of the primary outcomes
    c  controls: STATE vs FULL (history), WRONG (follow vs override), IRREL vs HEADER (length/format),
       FULL r=2 vs IRREL
    d  k moderation (k=4: 2 written steps vs k=8: 6 written steps, both r = 2)
    e  C2 self-generated prefixes: by r bin, source P x evaluation P
    f  Design B diagnostics (KL between exits, core-state cosine)
  4 claim map (protocol section 6), selected mechanically from the verdicts.
"""
import argparse
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from n12b import score, stats  # noqa: E402

PS = (1, 2, 3, 4, 5)
GATES = {"exec_fail_max": 0.02, "mass_median_min": 0.80, "copy_min": 0.90, "natural_end_min": 0.95}


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def item_lines(p, items):
    """Atomic item records -> flat per-P rows. Fatal on duplicate items, wrong prompt hash or incomplete P sets
    (the runner never writes those; their presence means the file was corrupted or merged incorrectly)."""
    rows, seen = [], set()
    for ln in jl(p):
        iid = ln["item_id"]
        if iid in seen:
            raise SystemExit(f"duplicate item record {iid} in {p}")
        seen.add(iid)
        if ln["prompt_sha256"] != items[iid]["prompt_sha256"]:
            raise SystemExit(f"prompt hash mismatch for {iid}")
        if sorted(r["P"] for r in ln["rows"]) != list(PS):
            raise SystemExit(f"incomplete P set for {iid}")
        rows += [dict(r, session=ln.get("session")) for r in ln["rows"]]
    return rows


def scored(raw, items):
    out, fails = [], {}
    for r in raw:
        it = items[r["item_id"]]
        s = score.score_row(it, r.get("first_logprobs"), r.get("structural_ok", True) and "exec_error" not in r)
        if s["status"] == "EXEC_FAIL":
            fails[r["P"]] = fails.get(r["P"], 0) + 1
            continue
        row = {"item_id": it["item_id"], "family_id": it["family_id"], "P": r["P"], "condition": it["condition"],
               "r": it["r"], "k": it["k"], **{k: v for k, v in s.items() if k not in ("p_category", "p_expect")}}
        for k, v in s["p_expect"].items():
            row[f"pw_{k}"] = v
        for k, v in s["p_category"].items():
            row[f"pc_{k}"] = v
        for k in ("kl_prev_exit_fullvocab", "core_cos_prev", "core_delta_norm"):
            if k in r:
                row[k] = r[k]
        if "source_P" in it:
            row["source_P"] = it["source_P"]
            row["cut"] = it["cut"]
            row["own_answer"] = it["own_answer"]
        out.append(row)
    return out, fails


def sel(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def rate(rows, f):
    xs = [r[f] for r in rows if r.get(f) is not None]
    return round(st.mean(xs), 4) if xs else None


def profile(rows):
    cats = ("BACKTRACK", "STAY", "ADVANCE", "TARGET", "OVERSHOOT", "OFF_CHAIN") + score.WRG
    n = len(rows)
    return {"n": n, **{c: round(sum(r["category"] == c for r in rows) / n, 4) for c in cats if any(r["category"] == c for r in rows)},
            "adv1": rate(rows, "adv1"), "progress": rate(rows, "progress"), "target": rate(rows, "target"),
            "candidate_mass_median": round(st.median(r["candidate_mass"] for r in rows), 4) if rows else None}


def two(rows, outcome):
    return {f"P{a}-P{b}": stats.contrast(rows, outcome, a, b) for a, b in ((3, 1), (5, 3))}


def diff_in_diff(rows_a, rows_b, outcome, pa, pb):
    """Family-level (depth contrast in A) - (depth contrast in B)."""
    da = dict(zip(sorted({r["family_id"] for r in rows_a}), stats.family_diffs(rows_a, outcome, pa, pb)))
    db = dict(zip(sorted({r["family_id"] for r in rows_b}), stats.family_diffs(rows_b, outcome, pa, pb)))
    d = [da[f] - db[f] for f in sorted(set(da) & set(db))]
    if len(d) < 2:
        return None
    return {"n_families": len(d), "estimate": st.mean(d), "p": stats.sign_flip_p(d), **stats.boot_ci(d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--stimuli", default=os.path.join(ROOT, "n12b", "n12b_stimuli.json"))
    a = ap.parse_args()
    S = json.load(open(a.stimuli))
    items = {i["item_id"]: i for i in S["main"] + S["self"]}
    R = json.load(open(os.path.join(a.run_dir, "results.json"))) if os.path.exists(os.path.join(a.run_dir, "results.json")) else {}
    c1, f1 = scored(item_lines(os.path.join(a.run_dir, "raw_c1.jsonl"), items), items)
    c2, f2 = scored(item_lines(os.path.join(a.run_dir, "raw_c2.jsonl"), items), items)
    n_exp = {P: sum(1 for _ in S["main"]) for P in PS}
    out = {"stimuli_sha256": S["sha256"], "gates_thresholds": GATES}

    # 1 validity gates
    c0 = R.get("C0", {})
    gates = {"C0_shared_forward": bool(c0.get("pass"))}
    per_P = {}
    for P in PS:
        full = sel(c1, condition="FULL", P=P)
        copy_rows = [r for r in full if r["r"] == 0]
        per_P[P] = {"exec_fail_rate": f1.get(P, 0) / max(1, n_exp[P]),
                    "mass_median_FULL": round(st.median(r["candidate_mass"] for r in full), 4) if full else None,
                    "copy_control_acc": rate(copy_rows, "target")}
        per_P[P]["valid"] = (per_P[P]["exec_fail_rate"] <= GATES["exec_fail_max"]
                             and (per_P[P]["mass_median_FULL"] or 0) >= GATES["mass_median_min"]
                             and (per_P[P]["copy_control_acc"] or 0) >= GATES["copy_min"])
    nat = [r for r in c2 if r.get("cut") == "natural_end" and r["P"] == r.get("source_P")]
    gates["natural_end_agreement"] = round(sum(r["pred"] == r["own_answer"] for r in nat) / len(nat), 4) if nat else None
    gates["per_P"] = per_P
    gates["primary_valid"] = gates["C0_shared_forward"] and all(per_P[P]["valid"] for P in (1, 3, 5))
    out["gates"] = gates

    # 2 primary
    prim_rows = sel(c1, condition="FULL", r=2)
    out["primary"] = stats.primary_analysis(prim_rows) if prim_rows else None
    if out["primary"] and not gates["primary_valid"]:
        out["primary"]["NOTE"] = "validity gate failed: primary verdicts are NOT interpretable (see gates)"

    # 3 secondary
    sec = {"profile": {}, "depth_r1_r3": {}, "prob_weighted_primary": {}, "controls": {}, "k_moderation": {},
           "self_generated": {}, "design_B": {}, "prediction_revision": {}, "progress_strict_sensitivity": {}}
    # prediction revision (secondary diagnostic): item-level transitions between the two P of each primary contrast
    by = {}
    for r in prim_rows:
        by.setdefault(r["item_id"], {})[r["P"]] = r
    for a_, b_ in ((3, 1), (5, 3), (2, 1), (4, 3), (5, 4)):
        pairs = [(v[b_], v[a_]) for v in by.values() if a_ in v and b_ in v]
        if not pairs:
            continue
        n = len(pairs)
        gain = sum(1 for x, y in pairs if x["target"] == 0 and y["target"] == 1) / n
        loss = sum(1 for x, y in pairs if x["target"] == 1 and y["target"] == 0) / n
        trans = {}
        for x, y in pairs:
            k = f"{x['category']}->{y['category']}"
            trans[k] = trans.get(k, 0) + 1
        sec["prediction_revision"][f"P{b_}->P{a_}"] = {
            "n_items": n, "target_incorrect_to_correct": round(gain, 4), "target_correct_to_incorrect": round(loss, 4),
            "net": round(gain - loss, 4), "gross": round(gain + loss, 4),
            "any_prediction_changed": round(sum(1 for x, y in pairs if x["pred"] != y["pred"]) / n, 4),
            "category_transitions": dict(sorted(trans.items(), key=lambda t: -t[1]))}
    sec["progress_strict_sensitivity"] = {
        "contrasts": two(prim_rows, "progress_strict"),
        "rule": "if a primary progress verdict would differ under progress_strict (overshoot = 0), the report says so and attributes the difference to overshooting"}
    for cond in ("FULL", "HEADER", "STATE", "WRONG", "IRREL"):
        for r in sorted({x["r"] for x in sel(c1, condition=cond)}):
            for P in PS:
                rows = sel(c1, condition=cond, r=r, P=P)
                if rows:
                    sec["profile"][f"{cond}|r{r}|P{P}"] = profile(rows)
    for r in (1, 3):
        rows = sel(c1, condition="FULL", r=r)
        sec["depth_r1_r3"][f"r{r}"] = {o: two(rows, o) for o in ("target", "progress", "adv1")}
    sec["prob_weighted_primary"] = {o: two(prim_rows, f"pw_{o}") for o in ("target", "progress")}
    for r in (1, 2):
        f_, s_ = sel(c1, condition="FULL", r=r), sel(c1, condition="STATE", r=r)
        sec["controls"][f"STATE_vs_FULL|r{r}"] = {
            "STATE_depth": {o: two(s_, o) for o in ("target", "progress")},
            "diff_in_diff_FULL_minus_STATE": {f"P{x}-P{y}": diff_in_diff(f_, s_, "progress", x, y) for x, y in ((3, 1), (5, 3))}}
        w = sel(c1, condition="WRONG", r=r)
        sec["controls"][f"WRONG|r{r}"] = {o: {"by_P": {P: rate(sel(w, P=P), o) for P in PS}, **two(w, o)}
                                         for o in ("follow_progress", "follow_target", "override")}
    h, irr = sel(c1, condition="HEADER"), sel(c1, condition="IRREL")
    sec["controls"]["IRREL_vs_HEADER"] = {o: {"by_P": {P: (rate(sel(irr, P=P), o), rate(sel(h, P=P), o)) for P in PS},
                                              "diff_in_diff": {f"P{x}-P{y}": diff_in_diff(irr, h, o, x, y) for x, y in ((3, 1), (5, 3))}}
                                          for o in ("progress", "target")}
    for k in (4, 8):
        rows = [r for r in prim_rows if r["k"] == k]
        sec["k_moderation"][f"k{k}"] = {o: two(rows, o) for o in ("target", "progress")}
    for sp in (1, 3, 5):
        for rb, lo, hi in (("r0", 0, 0), ("r1", 1, 1), ("r2", 2, 2), ("r3-4", 3, 4), ("r5+", 5, 99)):
            rows = [r for r in c2 if r.get("source_P") == sp and lo <= r["r"] <= hi]
            if rows:
                sec["self_generated"][f"src{sp}|{rb}"] = {P: profile(sel(rows, P=P)) for P in PS if sel(rows, P=P)}
    for P in (2, 3, 4, 5):
        rows = sel(c1, condition="FULL", P=P)
        sec["design_B"][f"P{P}_vs_P{P - 1}"] = {
            "kl_prev_exit_median": round(st.median(r["kl_prev_exit_fullvocab"] for r in rows), 5) if rows and "kl_prev_exit_fullvocab" in rows[0] else None,
            "core_cos_prev_median": round(st.median(r["core_cos_prev"] for r in rows), 5) if rows and "core_cos_prev" in rows[0] else None}
    out["secondary"] = sec
    out["exec_failures"] = {"C1": f1, "C2": f2}

    # 4 claim map
    out["claims"] = claims(out)
    print(json.dumps(out, indent=1, default=str))


def claims(out):
    if not out["primary"]:
        return ["No primary data."]
    if not out["gates"]["primary_valid"]:
        return ["A pre-registered validity gate failed. No claim about loop depth is made; the report describes the failure."]
    v = out["primary"]["study_verdict"]
    pr = out["primary"]["primary"]
    txt = {"MEANINGFUL_EFFECT": "With externally supplied reasoning prefixes, loop depth changed where the forced answer lands on the oracle chain by at least the smallest effect of interest in at least one primary contrast (directions and steps in the per-contrast verdicts)." + ("" if out["primary"]["study_detail"]["complete"] else " Other contrasts remain inconclusive."),
           "BOUNDED_NULL": "With externally supplied reasoning prefixes, all four primary contrasts satisfied their equivalence criteria: loop depth did not change behavioural chain progress or target accuracy by 0.10 or more in either step (1->3, 3->5), within the tested task and prefix format.",
           "MIXED": "Mixed result: some primary contrasts were resolved (equivalent or detectably non-zero) and others were not; no global claim. Contrast-level conclusions stand individually.",
           "INCONCLUSIVE": "Inconclusive: no primary contrast was either established or bounded within +-0.10."}[v]
    c = [txt, "Per contrast: " + "; ".join(f"{k}: {x['verdict']} ({x['estimate']:+.3f}, 90% CI {x['ci90'][0]:+.3f} to {x['ci90'][1]:+.3f})" for k, x in pr.items())]
    pq = out["primary"]["privileged_P3"]
    if any(x["privileged_P3"] for x in pq.values()):
        c.append("Privileged operating point: performance peaks at the post-training pass count P=3 (quadratic contrast positive and P5-P3 negative).")
    else:
        c.append("No evidence that P=3 is a privileged operating point by the pre-registered rule.")
    c.append("Interpretation: 'progress' is BEHAVIOURAL, i.e. which chain state the forced answer names. Predicting a later chain state does not show that the model internally traversed the intermediate states.")
    c.append("Scope: these claims concern answers forced after reasoning text WE supplied. Claims about the model's own (self-generated) reasoning rest only on the secondary C2 arm.")
    return c


if __name__ == "__main__":
    main()
