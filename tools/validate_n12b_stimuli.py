"""Independent oracle validation for n12b/n12b_stimuli.json. Re-derives every oracle field by PARSING THE RENDERED
PROMPT TEXT (cards, start, k, thinking lines). Imports nothing from n12b; uses only the standard library and the
pinned tokenizer.

  .venv/bin/python -I tools/validate_n12b_stimuli.py > n12b/stimuli_validation.json   (exit 1 on any failure)
"""
import collections
import hashlib
import json
import os
import re
import statistics as st
import sys

from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = Tokenizer.from_file(os.path.join(ROOT, "local/tokenizer/tokenizer.json"))
S = json.load(open(os.environ.get("N12B_STIMULI", os.path.join(ROOT, "n12b/n12b_stimuli.json"))))
CARD = re.compile(r"^Box ([A-Z][a-z]+)'s card names Box ([A-Z][a-z]+)\.$", re.M)
OPEN, BND, ANS = "<|message_model|><|content_thinking|>", "<|end_message|><|message_model|><|content_text|>", "ANSWER: Box"
STEP = re.compile(r"^Move (\d+): ([A-Z][a-z]+) -> ([A-Z][a-z]+)\.$")
HEAD = re.compile(r"^Need start at ([A-Z][a-z]+) and move (\d+) times\.$")
STATE = re.compile(r"^Done (\d+) of (\d+) moves\. Now at ([A-Z][a-z]+)\.$")
W = S["window"]
fails = collections.Counter()
examples = {}


def fail(tag, item):
    fails[tag] += 1
    examples.setdefault(tag, item["item_id"])


def ids(s):
    return TOK.encode(s, add_special_tokens=False).ids


def parse(item):
    p = item["prompt"]
    cards = dict(CARD.findall(p))
    start = re.search(r"Start at Box ([A-Z][a-z]+)\.", p).group(1)
    k = int(re.search(r"Number of moves to make: (\d+)\.", p).group(1))
    n = int(re.search(r"A row of (\d+) boxes", p).group(1))
    think = p.split(OPEN, 1)[1].split(BND, 1)[0]
    return cards, start, k, n, think


def walk(cards, s, m):
    out = [s]
    for _ in range(m):
        out.append(cards[out[-1]])
    return out


def check_common(item, cards, n):
    if len(cards) != n or sorted(cards.values()) != sorted(cards):
        fail("cards_not_permutation", item)
    if any(a == b for a, b in cards.items()):
        fail("fixed_point", item)
    if not item["prompt"].endswith(BND + ANS) or item["prompt"].count(BND) != 1:
        fail("bad_suffix", item)
    if sorted(item["candidate_first_ids"]) != sorted(cards):
        fail("candidates_not_boxes", item)
    if len(set(item["candidate_first_ids"].values())) != n:
        fail("first_token_collision", item)
    if hashlib.sha256(item["prompt"].encode()).hexdigest() != item["prompt_sha256"]:
        fail("hash", item)


def validate_designed(item):
    cards, start, k, n, think = parse(item)
    check_common(item, cards, n)
    o, cond, r = item["oracle"], item["condition"], item["r"]
    chain = walk(cards, start, k + W)
    if len(set(chain)) != len(chain):
        fail("window_wraps", item)
    if o["chain_window"] != chain or o["target"] != chain[k]:
        fail("oracle_chain", item)
    lines = think.split("\n")
    h = HEAD.match(lines[0])
    if not h or h.group(1) != start or int(h.group(2)) != k:
        fail("header", item)
    body = lines[1:]
    if cond in ("FULL", "HEADER", "WRONG"):
        steps = [STEP.match(x) for x in body]
        if not all(steps):
            fail("step_format", item)
            return
        j = len(steps)
        if [int(s.group(1)) for s in steps] != list(range(1, j + 1)):
            fail("step_numbering", item)
        prev = start
        for i, s in enumerate(steps, 1):
            a, b = s.group(2), s.group(3)
            if a != prev:
                fail("step_discontinuous", item)
            last_wrong = (cond == "WRONG" and i == j)
            if (cards[a] == b) == last_wrong:
                fail("step_truth", item)
            prev = b
        if item["j"] != j or r != (k - j if cond != "HEADER" else k) or (cond == "HEADER" and j != 0):
            fail("j_r", item)
        if cond == "WRONG":
            dch = walk(cards, prev, r + W)
            if o["decoy_chain"] != dch or o["decoy_target"] != dch[r] or set(dch) & set(chain):
                fail("decoy", item)
            if chain[k] in think or dch[r] in think:
                fail("target_named_in_prefix", item)
        else:
            if o["supplied_state"] != chain[j] or o["progress_origin_index"] != j:
                fail("supplied_state", item)
            if r > 0 and chain[k] in think:
                fail("target_named_in_prefix", item)
    elif cond == "STATE":
        m = STATE.match(body[0]) if len(body) == 1 else None
        if not m:
            fail("state_format", item)
            return
        j = int(m.group(1))
        if int(m.group(2)) != k or m.group(3) != chain[j] or item["j"] != j or r != k - j:
            fail("state_truth", item)
        if chain[k] in think:
            fail("target_named_in_prefix", item)
    elif cond == "IRREL":
        if any(nm in think for nm in cards if nm != start) or re.search(r"\d", "\n".join(body)):
            fail("irrel_has_state", item)
        if item["j"] != 0 or r != k:
            fail("j_r", item)
    else:
        fail("unknown_condition", item)


def validate_self(item):
    cards, start, k, n, think = parse(item)
    check_common(item, cards, n)
    chain = walk(cards, start, k + W)
    o = item["oracle"]
    if o["chain_window"] != chain or o["target"] != chain[k] or o["supplied_state"] != chain[item["j"]]:
        fail("self_oracle", item)
    if item["cut"] != "natural_end" and item["j"] > 0:
        last = think.rstrip().split("\n")[-1]
        if not (chain[item["j"] - 1] in last and chain[item["j"]] in last):
            fail("self_cut_not_at_step", item)
    if item["r"] != k - item["j"]:
        fail("self_r", item)


for it in S["main"] + S["val"]:
    (validate_self if it["condition"] == "SELF" else validate_designed)(it)
for it in S["self"]:
    validate_self(it)

# design balance and shortcut audits (main set)
main = S["main"]
core = [i for i in main if not i.get("supplement")]
sup = [i for i in main if i.get("supplement")]
cells = collections.Counter((i["condition"], i["k"], i["r"]) for i in core)
fam = collections.Counter(i["family_id"] for i in core)
if len(set(cells.values())) != 1 or len(set(fam.values())) != 1:
    fails["unbalanced"] += 1
sup_cells = collections.Counter((i["condition"], i["k"], i["r"]) for i in sup)
if sup and (set(sup_cells) != {("FULL", 4, 0), ("FULL", 4, 2), ("FULL", 8, 0), ("FULL", 8, 2)}
            or len(set(sup_cells.values())) != 1 or set(fam) & {i["family_id"] for i in sup}):
    fails["supplement_cells"] += 1
all_fams = {i["family_id"] for i in main}
# IRREL is token-length matched (+-2) to FULL r=2 of the same family and k
full2 = {(i["family_id"], i["k"]): len(ids(i["thinking"])) for i in core if i["condition"] == "FULL" and i["r"] == 2}
irr_d = [len(ids(i["thinking"])) - full2[(i["family_id"], i["k"])] for i in main if i["condition"] == "IRREL"]
if max(abs(d) for d in irr_d) > 2:
    fails["irrel_length"] += 1
# heuristic baselines that must be at or near chance for r >= 1
def last_named(it):
    nm = re.findall(r"\b([A-Z][a-z]{4})\b", it["thinking"])
    return nm[-1] if nm else None


heur = {}
for cond in ("FULL", "STATE", "WRONG"):
    xs = [i for i in main if i["condition"] == cond and i["r"] >= 1]
    tgt = (lambda i: i["oracle"]["target"])
    heur[f"copy_last_named|{cond}"] = sum(last_named(i) == tgt(i) for i in xs) / len(xs)
# answer listing position should be spread (no positional shortcut)
pos = []
for i in main:
    if i["condition"] == "FULL" and i["r"] == 2:
        listing = [a for a, _ in CARD.findall(i["prompt"])]
        pos.append(listing.index(i["oracle"]["target"]) / 39)
# boundary tokenization identical to the native transition
bnd_ids = ids(BND)
tok_lens = {c: st.mean(i["n_tokens"] for i in main if i["condition"] == c) for c in ("FULL", "HEADER", "STATE", "WRONG", "IRREL")}
report = {
    "n": {"main": len(main), "val": len(S["val"]), "self": len(S["self"]), "families_full_design": len(fam),
          "families_primary_cell": len({i["family_id"] for i in main if i["condition"] == "FULL" and i["r"] == 2}),
          "supplement_items": len(sup)},
    "cells": {f"{c}|k{k}|r{r}": v for (c, k, r), v in sorted(cells.items())},
    "supplement_cells": {f"{c}|k{k}|r{r}": v for (c, k, r), v in sorted(sup_cells.items())},
    "failures": dict(fails), "failure_examples": examples,
    "irrel_length_diff": {"min": min(irr_d), "max": max(irr_d), "mean": st.mean(irr_d)},
    "heuristic_baselines": heur,
    "target_listing_position": {"mean": st.mean(pos), "sd": st.pstdev(pos), "deciles": [
        sum(1 for x in pos if d / 10 <= x < (d + 1) / 10 or (d == 9 and x == 1.0)) for d in range(10)]},
    "boundary_ids": bnd_ids, "boundary_native": bnd_ids == [200010, 200001, 200004],
    "mean_prompt_tokens": {**tok_lens, "SELF": st.mean(i["n_tokens"] for i in S["self"]),
                           "VAL": st.mean(i["n_tokens"] for i in S["val"])},
    "max_prompt_tokens": max(i["n_tokens"] for i in main + S["self"] + S["val"]),
    "stimuli_sha256": S["sha256"],
}
report["ALL_PASS"] = (not fails) and report["boundary_native"] and all(v < 0.05 for v in heur.values())
print(json.dumps(report, indent=1))
sys.exit(0 if report["ALL_PASS"] else 1)
