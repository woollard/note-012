"""Offline design analysis for the Note 12b proposal (existing pilot-v1 CoT traces only; no inference).

For each of the 96 recorded traces: thinking->answer boundary format, the token offset (within thinking) at which
each hop i is first explicitly stated (a line naming chain[i-1] then chain[i], outside listing-order restatement),
and the implied "explicit-progress" read-off curve over a grid of token budgets.
  .venv/bin/python -I tools/analyze_budget_design.py > design/budget_design_analysis.json
"""
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import contextlib, io  # noqa: E402
with contextlib.redirect_stdout(io.StringIO()):  # verify_note12 prints its report at import; discard it
    from verify_note12 import chain_from_prompt, jl, ntok, restatement_lines  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
stim = {it["item_id"]: it for it in json.load(open(os.path.join(ROOT, "pilot/pilot_stimuli.json")))["cot"]}
rows = jl(os.path.join(ROOT, "runs/pilot/pilot-v1-run1/raw_cot.jsonl"))
BUDGETS = [0, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024]
BOUNDARY = "<|end_message|><|message_model|><|content_text|>"


def restated_line_mask(thinking, cards, listing):
    pos = {a: i for i, a in enumerate(listing)}
    lines = thinking.split("\n")
    info = []
    for ln in lines:
        names = [n for n in re.findall(r"\b([A-Z][a-z]{4})\b", ln) if n in cards or n in cards.values()]
        info.append(names[0] if len(names) == 2 and cards.get(names[0]) == names[1] else None)
    mask = [False] * len(lines)
    i = 0
    while i < len(lines):
        if info[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < len(lines) and info[j + 1] is not None and pos[info[j + 1]] == pos[info[j]] + 1:
            j += 1
        if j - i + 1 >= 3:
            for t in range(i, j + 1):
                mask[t] = True
        i = j + 1
    return lines, mask


out = []
for r in rows:
    it = stim[r["item_id"]]
    cards, ch, k, listing = chain_from_prompt(it["prompt_cot"])
    raw = r["raw"]
    m = re.match(r"<\|message_model\|><\|content_thinking\|>(.*?)<\|end_message\|>", raw, re.S)
    thinking = m.group(1) if m else ""
    boundary_ok = bool(m) and raw[m.end() - len("<|end_message|>"):].startswith(BOUNDARY)
    answer = raw.split(BOUNDARY, 1)[1] if BOUNDARY in raw else ""
    am = re.search(r"ANSWER: Box ([A-Z][a-z]+)", answer)
    lines, mask = restated_line_mask(thinking, cards, listing)
    # token offset of the end of each line
    offs, acc = [], ""
    for ln in lines:
        acc += ln + "\n"
        offs.append(ntok(acc))
    hop_tok = {}
    for i in range(1, k + 1):
        a, b = ch[i - 1], ch[i]
        for li, ln in enumerate(lines):
            if not mask[li] and a in ln and b in ln and ln.index(a) < ln.index(b):
                hop_tok[i] = offs[li]
                break
    # explicit progress at budget B = largest j such that hops 1..j are all stated by B
    def prog(B):
        j = 0
        while j + 1 in hop_tok and hop_tok[j + 1] <= B:
            j += 1
        return j
    n_think = ntok(thinking)
    out.append({
        "item": r["item_id"], "P": r["P"], "k": k, "n_think": n_think, "n_generated": r["n_generated"],
        "boundary_ok": boundary_ok, "answer_line": am.group(1) if am else None, "correct": (am.group(1) if am else None) == ch[k],
        "answer_in_thinking": "ANSWER: Box" in thinking, "restate_tok": restatement_lines(thinking, cards, listing)[0],
        "hops_stated": len(hop_tok), "hop_tok": hop_tok,
        "first_step_tok": hop_tok.get(1), "final_hop_tok": hop_tok.get(k),
        "progress": {B: prog(B) for B in BUDGETS},
    })

summ = {"n": len(out), "boundary_ok": sum(o["boundary_ok"] for o in out),
        "answer_line_present": sum(o["answer_line"] is not None for o in out),
        "correct": sum(o["correct"] for o in out), "answer_in_thinking": sum(o["answer_in_thinking"] for o in out),
        "all_hops_stated_in_order": sum(o["hops_stated"] == o["k"] for o in out), "cells": {}}
for P in (1, 3, 5):
    for k in (2, 4, 8, 16):
        c = [o for o in out if o["P"] == P and o["k"] == k]
        f = [o["final_hop_tok"] for o in c if o["final_hop_tok"] is not None]
        s1 = [o["first_step_tok"] for o in c if o["first_step_tok"] is not None]
        per_hop = [(o["final_hop_tok"] - o["first_step_tok"]) / (k - 1) for o in c
                   if o["final_hop_tok"] is not None and o["first_step_tok"] is not None and k > 1]
        summ["cells"][f"P{P}|k{k}"] = {
            "n": len(c), "think_tok_median": st.median(o["n_think"] for o in c),
            "think_tok_max": max(o["n_think"] for o in c),
            "first_step_tok_median": st.median(s1) if s1 else None,
            "final_hop_tok_median": st.median(f) if f else None, "final_hop_tok_max": max(f) if f else None,
            "tok_per_hop_median": round(st.median(per_hop), 1) if per_hop else None,
            "readoff_complete_at_B": {B: round(sum(o["progress"][B] >= k for o in c) / len(c), 3) for B in BUDGETS},
            "mean_remaining_hops_at_B": {B: round(st.mean(k - o["progress"][B] for o in c), 2) for B in BUDGETS},
        }
json.dump({"summary": summ, "traces": out}, sys.stdout, indent=1)
