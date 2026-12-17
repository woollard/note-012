"""Workflow E: the contextual controls side by side for one stimulus family.

  python3 examples/contextual_controls.py                       # family n12b-v1-0000, k = 8
  python3 examples/contextual_controls.py --family n12b-v1-0042 --k 4

For one family and one chain length k, every prefix condition is shown with the answer selected at each loop count:
  FULL r=0..3   complete correct reasoning prefix, r hops remaining (r = 0 is the copy control)
  STATE r=1,2   only the current state ("Done j of k moves. Now at s_j.")
  WRONG r=1,2   full prefix whose last step goes to a decoy box
  HEADER        task restatement only (no progress supplied; r = k)
  IRREL         task-neutral filler, token-length matched to FULL r=2 (r = k)
A selected answer is printed with its chain offset from the supplied state ("+r" is the target; for WRONG the
offset is along the decoy chain, and "TARGET!" marks the prompt-correct box). Recorded data only; no model is run.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from common import PS, chain_offset, items, rows_by_item, selected  # noqa: E402

ORDER = [("FULL", 0), ("FULL", 1), ("FULL", 2), ("FULL", 3), ("STATE", 1), ("STATE", 2), ("WRONG", 1), ("WRONG", 2),
         ("HEADER", None), ("IRREL", None)]


def cell(it, lp):
    s = selected(it, lp)
    if it["condition"] == "WRONG":
        if s["category"] == "PROMPT_TARGET":
            return f"{s['pred']} TARGET!"
        a = it["oracle"]["decoy_chain"].index(s["pred"]) if s["pred"] in it["oracle"]["decoy_chain"] else None
        return f"{s['pred']} d{a:+d}" if a is not None else f"{s['pred']} ({s['category'].lower()})"
    a = chain_offset(it, s["pred"])
    return f"{s['pred']} {'off' if a is None else format(a, '+d')}" + (" *" if s["category"] == "TARGET" else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="n12b-v1-0000")
    ap.add_argument("--k", type=int, default=8, choices=[4, 8])
    a = ap.parse_args()
    its = items()
    rows = rows_by_item("c1")
    fam = [i for i in its.values() if i["family_id"] == a.family and i["k"] == a.k and i["item_id"] in rows]
    if not fam:
        sys.exit(f"no recorded items for family {a.family}, k = {a.k}")
    by = {(i["condition"], i["r"]): i for i in fam}
    o = fam[0]["oracle"]
    print(f"family {a.family}, k = {a.k}: chain " + " -> ".join(o["chain_window"][: a.k + 1])
          + f"   (target {o['target']})\n")
    print(f"{'condition':12s} " + " ".join(f"{'P=' + str(P):16s}" for P in PS) + "  last line of the prefix")
    for cond, r in ORDER:
        it = by.get((cond, r if r is not None else a.k))
        if it is None:
            continue
        label = f"{cond} r={it['r']}"
        last = it["thinking"].splitlines()[-1]
        print(f"{label:12s} " + " ".join(f"{cell(it, rows[it['item_id']][P]['first_logprobs']):16s}" for P in PS)
              + f"  {last[:60]}")
    print("\n* = exact target.  Offsets: chain position of the selected answer minus the supplied state's position.")
    if any(i.get("supplement") for i in fam):
        print("(supplement family: only FULL r=0 and r=2 were built for it)")


if __name__ == "__main__":
    main()
