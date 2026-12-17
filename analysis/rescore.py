"""Workflow B: rescore the recorded candidate log-probabilities and rerun the pre-registered primary analysis.

  python3 analysis/rescore.py                       # frozen rules; asserts agreement with ANALYSIS.json
  python3 analysis/rescore.py --progress strict     # sensitivity: overshoot earns no credit
  python3 analysis/rescore.py --out runs/public-rescore-mine

No model is run. Every recorded row (C1 and C2, P = 1..5) is scored with the frozen chain-offset scorer
(src/n12b/score.py), using the same row construction as the frozen analysis (tools/analyze_n12b.py). The primary
contrasts are then recomputed with the frozen statistics (src/n12b/stats.py).

Writes to a new directory under runs/ (never into runs/n12b/):
  scored_rows.csv          one row per item x P: condition, r, k, selected answer, category, hops advanced,
                           target, progress, progress_strict, candidate mass, probability-weighted outcomes
  primary.json             the four primary contrasts, Holm, verdicts, study verdict
  agreement.json           comparison with the frozen ANALYSIS.json (frozen rule only)
"""
import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUN, new_output_dir, stimuli  # noqa: E402

FIELDS = ["item_id", "family_id", "condition", "r", "k", "P", "status", "pred", "tie", "category", "a", "target",
          "adv1", "progress", "progress_strict", "follow_progress", "override", "candidate_mass", "pw_target",
          "pw_progress", "source_P", "cut"]


def frozen_analysis_module():
    spec = importlib.util.spec_from_file_location("analyze_n12b", ROOT / "tools" / "analyze_n12b.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--progress", choices=["frozen", "strict"], default="frozen",
                    help="strict: use progress_strict (overshoot = 0) as the progress outcome")
    ap.add_argument("--out", help="output directory (default: a new runs/public-rescore-* directory)")
    a = ap.parse_args()
    A = frozen_analysis_module()
    from n12b import stats
    S = stimuli()
    items = {i["item_id"]: i for i in S["main"] + S["self"]}
    c1, f1 = A.scored(A.item_lines(str(RUN / "raw_c1.jsonl"), items), items)
    c2, f2 = A.scored(A.item_lines(str(RUN / "raw_c2.jsonl"), items), items)
    out = Path(a.out) if a.out else new_output_dir("rescore")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scored_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in c1 + c2:
            w.writerow(r)
    prim = A.sel(c1, condition="FULL", r=2)
    if a.progress == "strict":
        prim = [dict(r, progress=r["progress_strict"]) for r in prim]
    res = json.loads(json.dumps(stats.primary_analysis(prim)))
    (out / "primary.json").write_text(json.dumps(res, indent=1))
    print(f"scored rows: C1 {len(c1)}, C2 {len(c2)}; execution failures C1 {sum(f1.values())}, C2 {sum(f2.values())}")
    for k, v in res["primary"].items():
        print(f"  {k:16s} {v['estimate'] * 100:+7.2f} pp  95% CI [{v['ci95'][0] * 100:+.2f}, {v['ci95'][1] * 100:+.2f}]"
              f"  p_Holm {v['p_holm']:.4f}  {v['verdict']}")
    print(f"  study verdict: {res['study_verdict']}")
    if a.progress == "frozen":
        frozen = json.loads((RUN / "ANALYSIS.json").read_text())["primary"]
        same = res == frozen
        (out / "agreement.json").write_text(json.dumps({"primary_identical_to_ANALYSIS.json": same}, indent=1))
        print("agreement with the frozen ANALYSIS.json primary block: " + ("IDENTICAL" if same else "DIFFERENT"))
        if not same:
            sys.exit(1)
    print(f"written: {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    main()
