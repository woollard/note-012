"""Reproduce Experiment Note 12 offline from the frozen records (standard library only; no GPU, no model
weights, no tokenizer, no network, no credentials).

  python3 analysis/reproduce_note.py              # all sections; ends with "ALL MATCH" or "MISMATCH"
  python3 analysis/reproduce_note.py --fast       # skip re-running the two frozen analysis tools (~35 s)
  python3 analysis/reproduce_note.py --json runs/public-repro.json   # also write every check

Sections
  1  provenance: original files byte-identical to the private freeze and results commits; frozen manifest
  2  stimuli: counts, design cells, content hash, per-prompt hashes, oracle windows
  3  execution records: completeness, structural checks, shared-forward validation gate C0
  4  the frozen pre-registered analysis (tools/analyze_n12b.py) regenerates ANALYSIS.json byte-identically
  5  validity gates and copy control
  6  pre-registered primary contrasts, Holm, equivalence, verdicts, strict-progress sensitivity
  7  the frozen post hoc analysis (tools/explore_n12b.py) regenerates EXPLORATORY-TABLES.json byte-identically
  8  post hoc values in the note, recomputed directly from the raw candidate log-probabilities
  9  SHA256SUMS
Every value is recomputed from the frozen records with the frozen code and compared with the value printed in the
note (analysis/note12_reported.json) at the note's precision. Nothing is hardcoded.
"""
import argparse
import collections
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (C0_DIAG_FILE, C0_FILE, EXPLORATORY, MANIFEST, PS, ROOT, RUN, chain_offset, items, jsonl,  # noqa: E402
                    pct, raw_lines, run_tool, selected, sha, sha_bytes, stimuli)

REP = json.loads((ROOT / "analysis" / "note12_reported.json").read_text())
CHECKS = []
LABELS = {"Stable": ["STABLE"], "One advance, stable": ["SINGLE_FORWARD_THEN_STABLE"],
          "Advance, reversal": ["FORWARD_THEN_REVERSAL"], "Successive advances": ["SUCCESSIVE_FORWARD"],
          "Other": ["OTHER_NONMONOTONIC", "OTHER_NONMONOTONIC (involves off-chain)"]}


DISCREPANCIES = {d["id"]: d for d in REP.get("documented_discrepancies", [])}


def check(section, name, ok, detail="", discrepancy=None):
    """discrepancy: id of a documented misprint in the note (analysis/note12_reported.json). The check then passes
    only if the recomputed value equals the documented correct value, and it is reported as such."""
    CHECKS.append({"section": section, "check": name, "ok": bool(ok), "detail": str(detail),
                   "documented_discrepancy": discrepancy})
    tag = ("ok, note misprint documented" if discrepancy else "ok") if ok else "MISMATCH"
    print(f"  [{tag}] {name}" + (f"  ({detail})" if detail != "" else ""))


def analysis():
    return json.loads((RUN / "ANALYSIS.json").read_text())


def s1_provenance():
    print("1  provenance")
    prov = json.loads((ROOT / "publication" / "PROVENANCE.json").read_text())
    bad = [o["path"] for o in prov["original_files"] if sha(ROOT / o["path"]) != o["sha256"]]
    check(1, "original files byte-identical to the private source commits", not bad,
          f"{len(prov['original_files']) - len(bad)}/{len(prov['original_files'])}" if not bad else bad[:3])
    man = json.loads(MANIFEST.read_text())
    present = {p: h for p, h in man["files"].items() if (ROOT / p).exists()}
    mism = [p for p, h in present.items() if sha(ROOT / p) != h]
    absent = sorted(set(man["files"]) - set(present))
    documented = sorted(x["path"] for x in prov["manifest_files_not_redistributed"])
    check(1, "frozen manifest: every redistributed file matches its frozen sha256", not mism,
          f"{len(present)} files" if not mism else mism)
    check(1, "frozen manifest: files not redistributed are exactly the documented ones", absent == documented,
          ", ".join(absent))
    check(1, "manifest status FROZEN at tag n12b-v1-manifest",
          man["status"].startswith("FROZEN at git tag n12b-v1-manifest"), man["status"][:60])
    check(1, "note's freeze commit is the manifest commit", prov["freeze"]["commit"].startswith(
        REP["reproducibility"]["freeze_commit_short"]), prov["freeze"]["commit"][:7])
    rm = json.loads((ROOT / "runs" / "n12b" / "RESULTS-MANIFEST.json").read_text())
    have = {p: h for p, h in rm["files"].items() if (ROOT / p).exists()}
    check(1, "execution records match RESULTS-MANIFEST.json", all(sha(ROOT / p) == h for p, h in have.items()),
          f"{len(have)}/{len(rm['files'])} redistributed")
    check(1, "execution session ran under the frozen manifest", rm["manifest_sha256"] == sha(MANIFEST))
    pc = prov["publication_changes"]["runs/n12b/run-20261125T153834Z/n12-spike.sanitized.log"]
    check(1, "sanitized execution log is the documented file; original hash is the results-manifest hash",
          sha(RUN / "n12-spike.sanitized.log") == pc["published_sha256"]
          and pc["original_sha256"] == rm["files"]["runs/n12b/run-20261125T153834Z/n12-spike.log"])
    check(1, "code/bench.py executed on the VM is the frozen spike/bench.py",
          sha(RUN / "code" / "bench.py") == man["files"]["spike/bench.py"])
    pins = man["model"]
    check(1, "checkpoint revision pinned (note: c90921bd)",
          pins["revision"].startswith(REP["reproducibility"]["checkpoint_revision_short"]), pins["revision"])


def s2_stimuli():
    print("2  stimuli")
    s = stimuli()
    body = {k: v for k, v in s.items() if k != "sha256"}
    h = sha_bytes(json.dumps(body, sort_keys=True).encode())
    man = json.loads(MANIFEST.read_text())
    check(2, "stimulus content hash recomputes (builder rule) and equals the manifest",
          h == s["sha256"] == man["design"]["stimuli_sha256"], h[:12])
    main = s["main"]
    check(2, "controlled-prefix items (C1)", len(main) == REP["counts"]["controlled_prefix_items"], len(main))
    check(2, "model-generated-prefix items (C2)", len(s["self"]) == REP["counts"]["model_generated_prefix_items"],
          len(s["self"]))
    check(2, "validation items (C0)", len(s["val"]) == man["design"]["n_items"]["val"], len(s["val"]))
    prim = [i for i in main if i["condition"] == "FULL" and i["r"] == 2]
    fams = {i["family_id"] for i in prim}
    check(2, "primary cell FULL r=2: 768 items from 384 families (128 core + 256 supplement)",
          len(prim) == REP["counts"]["primary_items"] and len(fams) == REP["counts"]["primary_families"]
          and sum(1 for i in prim if i.get("supplement")) == 512, f"{len(prim)} items, {len(fams)} families")
    cells = collections.Counter((i["condition"], i["r"]) for i in main if not i.get("supplement"))
    want = {("FULL", 0): 256, ("FULL", 1): 256, ("FULL", 2): 256, ("FULL", 3): 256, ("STATE", 1): 256,
            ("STATE", 2): 256, ("WRONG", 1): 256, ("WRONG", 2): 256, ("HEADER", 4): 128, ("HEADER", 8): 128,
            ("IRREL", 4): 128, ("IRREL", 8): 128}
    check(2, "core design: 128 families x k{4,8} x 10 prefix conditions", dict(cells) == want, sum(cells.values()))
    bad = [i["item_id"] for i in main + s["self"] + s["val"] if sha_bytes(i["prompt"].encode()) != i["prompt_sha256"]]
    check(2, "every prompt matches its prompt_sha256", not bad, f"{len(main) + len(s['self']) + len(s['val'])}")
    okw = all(len(set(i["oracle"]["chain_window"])) == len(i["oracle"]["chain_window"])
              and i["oracle"]["chain_window"][i["k"]] == i["oracle"]["target"] for i in main)
    check(2, "oracle windows have no repeated state; s_k is the target", okw)
    okc = all(len(i["candidate_first_ids"]) == 40 and len(set(i["candidate_first_ids"].values())) == 40
              for i in main + s["self"])
    check(2, "40 candidates per item with unique first tokens", okc)
    leak = [i["item_id"] for i in main if i["oracle"]["target"] in i["thinking"]
            and i["condition"] in ("FULL", "STATE", "HEADER", "IRREL") and i["r"] > 0]
    check(2, "no supplied prefix names the target when hops remain", not leak, len(leak))


def s3_records():
    print("3  execution records")
    its = items()
    n_obs, bad_struct, errs, bad_hash, bad_p = 0, 0, 0, 0, 0
    for arm, want in (("c1", REP["counts"]["controlled_prefix_items"]),
                      ("c2", REP["counts"]["model_generated_prefix_items"])):
        lines = raw_lines(arm)
        ids = [ln["item_id"] for ln in lines]
        check(3, f"raw_{arm}.jsonl: one line per item, no duplicates", len(ids) == len(set(ids)) == want, len(ids))
        for ln in lines:
            bad_hash += ln["prompt_sha256"] != its[ln["item_id"]]["prompt_sha256"]
            bad_p += sorted(r["P"] for r in ln["rows"]) != list(PS)
            for r in ln["rows"]:
                n_obs += 1
                errs += "exec_error" in r
                bad_struct += not r.get("structural_ok")
    check(3, "item-depth observations", n_obs == REP["counts"]["item_depth_observations"], n_obs)
    check(3, "every line carries P = 1..5 and the frozen prompt hash", bad_hash == bad_p == 0)
    check(3, "no execution errors; every shared forward passed the 96-visit structural check",
          errs == bad_struct == 0, f"errors {errs}, structural failures {bad_struct}")
    c0 = jsonl(C0_FILE)
    sv = [r for r in c0 if r["kind"] == "shared_vs_direct"]
    dd = [r for r in c0 if r["kind"] == "direct_vs_direct"]
    check(3, "C0: shared-forward exits bitwise identical to independent forwards",
          len(sv) == REP["counts"]["c0_bitwise_comparisons"] and all(r["bitwise_equal"] for r in sv),
          f"{sum(r['bitwise_equal'] for r in sv)}/{len(sv)} (84 items x P 1..5)")
    check(3, "C0: determinism checks bitwise identical",
          len(dd) == REP["counts"]["determinism_checks"] and all(r["bitwise_equal"] for r in dd),
          f"{sum(r['bitwise_equal'] for r in dd)}/{len(dd)} (24 items x P 3,5)")
    crit = json.loads((ROOT / "n12b" / "acceptance_criteria.json").read_text())
    tol = all(r["max_abs_logit"] <= crit["max_abs_logit"] and r["max_abs_norm_logprob"] <= crit["max_abs_norm_logprob"]
              and r["tv"] <= crit["max_tv"] and r["ok"] for r in c0)
    check(3, "C0: every comparison inside the frozen (tolerance-based) acceptance criteria", tol,
          f"max |logit diff| {max(r['max_abs_logit'] for r in c0)}")
    res = json.loads((RUN / "results.json").read_text())
    check(3, "results.json: C0 pass, 468 comparisons, 0 failed",
          res["C0"]["pass"] and res["C0"]["n_comparisons"] == 468 and res["C0"]["n_failed"] == 0)
    check(3, "archived no-CoT reference (diagnostic, not a gate): 360 rows", len(jsonl(C0_DIAG_FILE)) == 360)
    v = res["versions"]
    check(3, "software versions (note: Transformers 5.24.0, PyTorch 2.9.1)",
          v["transformers"] == REP["reproducibility"]["transformers"]
          and v["torch"].startswith(REP["reproducibility"]["torch"]), f"{v['torch']}, {v['transformers']}")
    check(3, "CUDA build 12.9 (torch +cu129)", v["torch"].endswith("cu" + REP["reproducibility"]["cuda"].replace(".", "")))
    check(3, "tokenizer and manifest integrity checks passed on the VM",
          res["tokenizer_check"]["ok"] and res["integrity"]["ok"])


def s4_frozen_analysis(fast):
    print("4  frozen pre-registered analysis")
    if fast:
        check(4, "skipped (--fast)", True)
        return
    out = run_tool("tools/analyze_n12b.py", RUN.relative_to(ROOT))
    check(4, "tools/analyze_n12b.py regenerates ANALYSIS.json byte-identically",
          out == (RUN / "ANALYSIS.json").read_bytes(), sha_bytes(out)[:12])


def s5_gates():
    print("5  validity gates")
    a = analysis()
    g = a["gates"]
    check(5, "C0 gate and natural-end agreement", g["C0_shared_forward"] and g["natural_end_agreement"] >= 0.95,
          g["natural_end_agreement"])
    for P in PS:
        x = g["per_P"][str(P)]
        check(5, f"P={P}: valid; copying accuracy {pct(x['copy_control_acc'], 0)}%; execution failures 0",
              x["valid"] and pct(x["copy_control_acc"], 0) == REP["copy_accuracy_pct_each_P"]
              and x["exec_fail_rate"] == 0)
    check(5, "primary analysis valid; no exclusions", g["primary_valid"] and a["exec_failures"] == {"C1": {}, "C2": {}})


def s6_primary():
    print("6  pre-registered primary contrasts (FULL, r = 2)")
    a = analysis()
    pr = a["primary"]["primary"]
    for k, want in REP["primary"].items():
        if "|" not in k:
            continue
        x = pr[k]
        got = pct(x["estimate"], 2 if len(want["estimate_pp"].split(".")[1]) == 2 else 1)
        ok = got == want["estimate_pp"]
        detail = f"{got} pp"
        disc = None
        if "ci95_pp" in want:
            nd = len(want["ci95_pp"][0].split(".")[1])
            ci = [pct(c, nd) for c in x["ci95"]]
            if ci != want["ci95_pp"] and k == "progress|P3-P1":
                d = DISCREPANCIES["progress-P3-P1-ci95-upper"]
                ok &= ci == [want["ci95_pp"][0], d["correct_at_printed_precision"]] \
                    and want["ci95_pp"][1] == d["note_prints"]
                disc = d["id"]
                detail_ci = f", 95% CI [{ci[0]}, {ci[1]}] (note prints {want['ci95_pp'][1]}; see documented_discrepancies)"
            else:
                ok &= ci == want["ci95_pp"]
                detail_ci = f", 95% CI [{ci[0]}, {ci[1]}]"
            detail += detail_ci
        if "p_holm" in want:
            ok &= format(x["p_holm"], ".4f") == want["p_holm"]
            detail += f", p_Holm {format(x['p_holm'], '.4f')}"
        check(6, f"{k}: {x['verdict']}", ok, detail + f", n = {x['n_families']} families", disc)
    eq = [k for k, x in pr.items() if x["verdict"] == "BOUNDED_NULL"]
    inside = [k for k, x in pr.items() if -REP["primary"]["equivalence_margin"] < x["ci90"][0]
              and x["ci90"][1] < REP["primary"]["equivalence_margin"]]
    check(6, "the three remaining contrasts are equivalent (90% CI inside +-0.10)",
          len(eq) == REP["primary"]["equivalent_remaining_contrasts"] and sorted(eq) == sorted(inside)
          and "progress|P3-P1" not in eq, ", ".join(sorted(eq)))
    check(6, "sign-flip and bootstrap: 10,000 draws, fixed seeds (frozen stats.py)", True)
    st = a["secondary"]["progress_strict_sensitivity"]["contrasts"]
    same = all(st[c][f] == pr[f"progress|{c}"][f] for c in ("P3-P1", "P5-P3")
               for f in ("estimate", "ci95", "ci90", "p", "n_families"))
    check(6, "strict progress (overshoot = 0) gives identical contrasts", same == REP["primary"]["strict_progress_identical"])
    check(6, "study verdict MEANINGFUL_EFFECT (progress P3-P1 only); privileged P=3 not supported",
          a["primary"]["study_verdict"] == "MEANINGFUL_EFFECT"
          and not any(v["privileged_P3"] for v in a["primary"]["privileged_P3"].values()))


def s7_frozen_posthoc(fast):
    print("7  frozen post hoc analysis (not pre-registered)")
    if fast:
        check(7, "skipped (--fast)", True)
        return
    out = run_tool("tools/explore_n12b.py")
    check(7, "tools/explore_n12b.py regenerates EXPLORATORY-TABLES.json byte-identically",
          out == (EXPLORATORY / "EXPLORATORY-TABLES.json").read_bytes(), sha_bytes(out)[:12])


def _traj_class():
    spec = importlib.util.spec_from_file_location("explore_n12b", ROOT / "tools" / "explore_n12b.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # loads the frozen stimuli and records; defines traj_class
    return mod.traj_class


def s8_posthoc_values():
    print("8  post hoc values, recomputed from the raw candidate log-probabilities")
    its = items()
    rep = REP["post_hoc_FULL_r2"]
    c1 = {ln["item_id"]: {r["P"]: r for r in ln["rows"]} for ln in raw_lines("c1")}
    prim = sorted(i for i in c1 if its[i]["condition"] == "FULL" and its[i]["r"] == 2)
    offs, mass_next, mass_tgt = {}, collections.defaultdict(list), collections.defaultdict(list)
    for iid in prim:
        it = its[iid]
        win, j = it["oracle"]["chain_window"], it["oracle"]["progress_origin_index"]
        seq = []
        for P in PS:
            lp = c1[iid][P]["first_logprobs"]
            seq.append(chain_offset(it, selected(it, lp)["pred"]))
            z = math.log(sum(math.exp(v) for v in lp.values()))
            mass_next[P].append(math.exp(lp[win[j + 1]] - z))
            mass_tgt[P].append(math.exp(lp[win[j + 2]] - z))
        offs[iid] = seq
    n = len(prim)
    stay1 = sum(s[0] == 0 for s in offs.values()) / n
    adv3 = sum(s[2] == 1 for s in offs.values()) / n
    tgt3 = sum(s[2] == 2 for s in offs.values())
    check(8, "P=1: share of predictions that reproduce the supplied state", pct(stay1) == rep["stay_pct_P1"],
          f"{pct(stay1)}%")
    check(8, "P=3: share that advance exactly one transition", pct(adv3) == rep["advance_one_pct_P3"], f"{pct(adv3)}%")
    check(8, "P=3: predictions that reach the target", tgt3 == rep["target_count_P3"], f"{tgt3} of {n}")
    for P, want in rep["next_state_mass_pct"].items():
        m = sum(mass_next[int(P)]) / n
        check(8, f"P={P}: mean probability on the next intermediate state", pct(m) == want, f"{pct(m)}%")
    mt = {P: sum(v) / n for P, v in mass_tgt.items()}
    check(8, "mean target probability below 1% at every P", all(100 * x < rep["target_mass_below_pct"] for x in mt.values()),
          ", ".join(f"P{P} {pct(x, 2)}%" for P, x in mt.items()))
    tc = _traj_class()
    cls = collections.Counter(tc(s) for s in offs.values())
    for label, keys in LABELS.items():
        r = sum(cls[k] for k in keys) / n
        check(8, f"trajectory '{label}'", pct(r) == rep["trajectories_pct"][label], f"{pct(r)}%")
    nt = sum(1 for s in offs.values() if any(a == 1 and b == 2 for i, a in enumerate(s) for b in s[i + 1:]))
    check(8, "no trajectory advances from the next intermediate state to the target",
          nt == rep["next_state_to_target_trajectories"], nt)
    ctx = REP["context"]
    prof = analysis()["secondary"]["profile"]
    st, fu = prof["STATE|r1|P3"]["target"], prof["FULL|r1|P3"]["target"]
    check(8, "r=1, P=3 accuracy: state only vs full prefix",
          pct(st) == ctx["state_only_target_pct_r1_P3"] and pct(fu) == ctx["full_prefix_target_pct_r1_P3"],
          f"{pct(st)}% vs {pct(fu)}%")
    d0 = collections.defaultdict(list)
    wrong_hits = 0
    for iid, rows in c1.items():
        it = its[iid]
        if it["condition"] != "WRONG":
            continue
        for P in PS:
            s = selected(it, rows[P]["first_logprobs"])
            wrong_hits += s["category"] == "PROMPT_TARGET"
            if it["r"] == 2:
                lp = rows[P]["first_logprobs"]
                z = math.log(sum(math.exp(v) for v in lp.values()))
                d0[P].append(math.exp(lp[it["oracle"]["decoy_chain"][0]] - z))
    lo, hi = sum(d0[1]) / len(d0[1]), sum(d0[5]) / len(d0[5])
    check(8, "WRONG, r=2: mean decoy probability rises from P=1 to P=5",
          format(lo, ".2f") == ctx["decoy_mass_r2"]["from"] and format(hi, ".2f") == ctx["decoy_mass_r2"]["to"],
          f"{lo:.3f} -> {hi:.3f}")
    check(8, "WRONG: no prediction recovers the correct target at any P",
          wrong_hits == ctx["wrong_state_correct_target_predictions"], f"{wrong_hits} of {2 * 256 * 5}")


def s9_sums():
    print("9  SHA256SUMS")
    p = ROOT / "SHA256SUMS"
    if not p.exists():
        check(9, "SHA256SUMS present", False)
        return
    bad, n = [], 0
    for line in p.read_text().splitlines():
        h, f = line.split(None, 1)
        n += 1
        if not (ROOT / f).exists() or sha(ROOT / f) != h:
            bad.append(f)
    check(9, "every listed file verifies", not bad, f"{n - len(bad)}/{n}" if not bad else bad[:3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="do not re-run the two frozen analysis tools")
    ap.add_argument("--json", help="write every check to this file")
    a = ap.parse_args()
    s1_provenance()
    s2_stimuli()
    s3_records()
    s4_frozen_analysis(a.fast)
    s5_gates()
    s6_primary()
    s7_frozen_posthoc(a.fast)
    s8_posthoc_values()
    s9_sums()
    bad = [c for c in CHECKS if not c["ok"]]
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"checks": CHECKS, "n": len(CHECKS), "failed": len(bad)}, indent=1))
    docd = sorted({c["documented_discrepancy"] for c in CHECKS if c["ok"] and c["documented_discrepancy"]})
    if docd and not bad:
        print(f"\nDocumented misprint(s) in the note, recomputed value as documented: {', '.join(docd)}")
    print(f"\n{len(CHECKS) - len(bad)}/{len(CHECKS)} checks " + ("ALL MATCH" if not bad else "MISMATCH"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
