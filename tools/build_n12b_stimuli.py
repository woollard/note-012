"""Build n12b/n12b_stimuli.json (namespaces n12b-v1, n12b-v1-val; arm C2 from archived pilot-v1 traces).

  .venv/bin/python -I tools/build_n12b_stimuli.py [--families 128]

Sets:
  main  C1  : N_FAMILIES (128) families x k {4,8} x 10 prefix conditions (stimuli.build_family_items), plus
              SUPPLEMENT (256) further families carrying only FULL r=2 (primary cell) and FULL r=0 (copy control);
              primary cell n = 384 families (power: n12b/power_size_search.json)
  val   C0  : 12 fresh validation families x 6 representative conditions (shared-forward numerical check only)
  self  C2  : 96 archived pilot-v1 traces cut at explicit step boundaries + natural end (secondary)
Oracle fields are for offline scoring only; the runner renders nothing but `prompt`.
"""
import argparse
import hashlib
import json
import os
import re
import sys

from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from n12b import selfgen, stimuli  # noqa: E402

TOK = Tokenizer.from_file(os.path.join(ROOT, "local/tokenizer/tokenizer.json"))
POOL = json.load(open(os.path.join(ROOT, "data/namepool-v1.json")))["names"]
FIRST = {e["name"]: e["ids"][0] for e in POOL}
VAL_FAMILIES = 12
VAL_PICK = [(4, "HEADER", 4), (4, "FULL", 0), (8, "FULL", 0), (8, "STATE", 2), (8, "WRONG", 1), (8, "IRREL", 8)]
CARD = re.compile(r"Box ([A-Z][a-z]+)'s card names Box ([A-Z][a-z]+)\.")


def ntok(s):
    return len(TOK.encode(s, add_special_tokens=False).ids)


def with_tokens(items):
    for it in items:
        it["n_tokens"] = ntok(it["prompt"])
    return items


def self_items():
    stim = {it["item_id"]: it for it in json.load(open(os.path.join(ROOT, "pilot/pilot_stimuli.json")))["cot"]}
    out = []
    for line in open(os.path.join(ROOT, "runs/pilot/pilot-v1-run1/raw_cot.jsonl")):
        row = json.loads(line)
        it = stim[row["item_id"]]
        cards = dict(CARD.findall(it["prompt_cot"]))
        listing = [a for a, _ in CARD.findall(it["prompt_cot"])]
        k = it["k"]
        chain = [re.search(r"Start at Box ([A-Z][a-z]+)\.", it["prompt_cot"]).group(1)]
        for _ in range(k + stimuli.WINDOW):
            chain.append(cards[chain[-1]])
        m = re.match(r"<\|message_model\|><\|content_thinking\|>(.*?)<\|end_message\|>", row["raw"], re.S)
        thinking = m.group(1)
        ans = re.search(r"ANSWER: Box ([A-Z][a-z]+)", row["raw"].split(stimuli.BOUNDARY, 1)[1])
        for lab, off, j in selfgen.cuts(thinking, chain, k, cards, listing):
            prefix = thinking[:off]
            prompt = it["prompt_cot"] + stimuli.THINK_OPEN + prefix + stimuli.BOUNDARY + stimuli.ANSWER_PREFIX
            out.append({"item_id": f"{row['item_id']}-srcP{row['P']}-{lab}", "family_id": it["family_id"],
                        "source_item": row["item_id"], "source_P": row["P"], "k": k, "condition": "SELF",
                        "cut": lab, "r": k - j, "j": j, "prompt": prompt,
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                        "oracle": {"chain_window": chain, "target": chain[k], "supplied_state": chain[j],
                                   "progress_origin_index": j},
                        "own_answer": ans.group(1) if ans else None,
                        "candidate_first_ids": {n: FIRST[n] for n in it["candidates"]}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", type=int, default=128)
    ap.add_argument("--supplement", type=int, default=256,
                    help="extra families carrying only the primary cell (FULL r=2) and the copy control (FULL r=0)")
    a = ap.parse_args()
    main_items = []
    for f in stimuli.make_families(stimuli.NAMESPACE, a.families, POOL):
        main_items += stimuli.build_family_items(f, ntok, FIRST)
    fams = stimuli.make_families(stimuli.NAMESPACE, a.families + a.supplement, POOL)
    for f in fams[a.families:]:
        for it in stimuli.build_family_items(f, ntok, FIRST):
            if it["condition"] == "FULL" and it["r"] in (0, 2):
                it["supplement"] = True
                main_items.append(it)
    val = []
    for f in stimuli.make_families(stimuli.VAL_NAMESPACE, VAL_FAMILIES, POOL):
        its = {(i["k"], i["condition"], i["r"]): i for i in stimuli.build_family_items(f, ntok, FIRST)}
        val += [its[key] for key in VAL_PICK]
    selfs = self_items()
    # 12 longest natural-end self prefixes join the validation set (representative long prefixes)
    longest = sorted((s for s in selfs if s["cut"] == "natural_end"), key=lambda s: -len(s["prompt"]))[:12]
    out = {"namespace": stimuli.NAMESPACE, "val_namespace": stimuli.VAL_NAMESPACE, "effort": stimuli.EFFORT,
           "n_families": a.families,
           "supplement": {"families": a.supplement, "cells": ["FULL r=0", "FULL r=2"], "k": list(stimuli.K_LEVELS)},
           "k_levels": list(stimuli.K_LEVELS), "window": stimuli.WINDOW,
           "main": with_tokens(main_items), "val": with_tokens(val) + [dict(s, n_tokens=ntok(s["prompt"]))
                                                                        for s in longest],
           "self": with_tokens(selfs)}
    blob = json.dumps(out, sort_keys=True)
    out["sha256"] = hashlib.sha256(blob.encode()).hexdigest()
    os.makedirs(os.path.join(ROOT, "n12b"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "n12b", "n12b_stimuli.json"), "w"), sort_keys=True)
    print(json.dumps({"main": len(out["main"]), "val": len(out["val"]), "self": len(out["self"]),
                      "sha256": out["sha256"]}))


if __name__ == "__main__":
    main()
