"""Workflow D: inspect one item: its prompt, oracle chain and the recorded readout at every loop count P.

  python3 examples/inspect_item.py                                  # default: a "one advance, stable" item
  python3 examples/inspect_item.py --trajectory FORWARD_THEN_REVERSAL
  python3 examples/inspect_item.py n12b-v1-0114-k08-FULL-r2 --show-prompt
  python3 examples/inspect_item.py pilot-v1-0000-k02-srcP1-j0       # a model-generated prefix (arm C2)

Reads only the frozen stimuli and the recorded candidate log-probabilities; no model is run. The selected answer,
its category and its progress credit come from the frozen scorer (src/n12b/score.py). Probabilities are over the
40 candidate names (renormalised). Trajectory classes are those of the post hoc analysis (tools/explore_n12b.py):
STABLE, SINGLE_FORWARD_THEN_STABLE ("one advance, stable"), FORWARD_THEN_REVERSAL, SUCCESSIVE_FORWARD,
OTHER_NONMONOTONIC; the default item is the post hoc analysis's own example of the most common class.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from common import EXPLORATORY, PS, chain_offset, items, rows_by_item, selected  # noqa: E402

DEFAULT_CLASS = "SINGLE_FORWARD_THEN_STABLE"


def probs(lp):
    z = math.log(sum(math.exp(v) for v in lp.values()))
    return {n: math.exp(v - z) for n, v in lp.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("item_id", nargs="?")
    ap.add_argument("--trajectory", help="show the post hoc example item of this trajectory class (FULL, r = 2)")
    ap.add_argument("--show-prompt", action="store_true", help="print the full rendered prompt")
    a = ap.parse_args()
    if a.item_id is None:
        ex = json.loads((EXPLORATORY / "EXPLORATORY-TABLES.json").read_text())["2_trajectory_examples"]["FULL|r2"]
        cls = a.trajectory or DEFAULT_CLASS
        if cls not in ex:
            sys.exit(f"unknown class {cls}; one of {sorted(ex)}")
        a.item_id = ex[cls]["item_id"]
        print(f"post hoc example of trajectory class {cls}")
    its = items()
    if a.item_id not in its:
        sys.exit(f"unknown item {a.item_id}")
    it = its[a.item_id]
    arm = "c2" if it["condition"] == "SELF" else "c1"
    rows = rows_by_item(arm).get(a.item_id)
    o = it["oracle"]
    print(f"\n{it['item_id']}   condition {it['condition']}   k = {it['k']} hops   j = {it['j']} supplied   "
          f"r = {it['r']} remaining" + (f"   (source P = {it['source_P']}, cut {it['cut']})" if arm == "c2" else ""))
    win, j = o["chain_window"], o["progress_origin_index"]
    marks = []
    for i, n in enumerate(win):
        tag = "supplied" if (i == j and it["condition"] != "WRONG") else "target" if i == it["k"] else ""
        marks.append(f"s{i}={n}" + (f" [{tag}]" if tag else ""))
    print("oracle chain window: " + "  ".join(marks))
    if it["condition"] == "WRONG":
        print("decoy chain (supplied wrong state d0): " + "  ".join(f"d{i}={n}" for i, n in enumerate(o["decoy_chain"])))
    if a.show_prompt:
        print("\n--- prompt ---\n" + it["prompt"] + "\n--- end ---")
    else:
        th = it.get("thinking") or it["prompt"].split("<|content_thinking|>", 1)[1].split("<|end_message|>")[0]
        print("\nsupplied thinking prefix:\n  " + (th.replace("\n", "\n  ") if len(th) < 2500 else th[:2500] + " ..."))
    if rows is None:
        print("\n(validation item: used only in the C0 gate; see raw_c0)")
        return
    wrong = it["condition"] == "WRONG"
    print("\n  P  selected  offset  category          progress  " + ("p(true s_j)" if wrong else "p(supplied)")
          + "  p(next)  p(target)"
          + ("  p(decoy d0)" if it["condition"] == "WRONG" else "") + "  core cos(prev)")
    for P in PS:
        r = rows[P]
        s = selected(it, r["first_logprobs"])
        q = probs(r["first_logprobs"])
        a_ = chain_offset(it, s["pred"])
        if wrong:
            dch = o["decoy_chain"]
            off = f"d{dch.index(s['pred']):+d}" if s["pred"] in dch else ("off" if a_ is None else f"{a_:+d}")
        else:
            off = "off" if a_ is None else f"{a_:+d}"
        nxt = win[j + 1] if j + 1 < len(win) else None
        prog = s.get("progress") if it["condition"] != "WRONG" else s.get("follow_progress")
        line = (f"  {P}  {s['pred']:8s}  {off:>6s}  {s['category']:16s}  "
                f"{'' if prog is None else format(prog, '.2f'):>8s}  {q[win[j]]:11.3f}  "
                f"{(q[nxt] if nxt else float('nan')):7.3f}  {q[o['target']]:9.3f}")
        if it["condition"] == "WRONG":
            line += f"  {q[o['decoy_chain'][0]]:11.3f}"
        line += f"  {r['core_cos_prev']:.4f}" if "core_cos_prev" in r else "  -"
        print(line + ("  (tie)" if s["tie"] else ""))
    print("\noffset = chain position of the selected answer minus the supplied state's position (+r = target)."
          + (" For WRONG, d+a = a steps along the decoy chain from the supplied wrong box d0; p(next) and p(target)"
             " refer to the true chain." if wrong else ""))


if __name__ == "__main__":
    main()
