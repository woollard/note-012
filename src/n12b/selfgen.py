"""Arm C2 (secondary): SELF-GENERATED prefixes, i.e. the model's own pilot-v1 reasoning traces, cut at explicit
step boundaries. New forward passes on archived text only; pilot-v1 gates and observations are not reused.

A hop i counts as explicitly stated at the first line (outside a listing-order restatement block of >= 3 lines)
that names s_{i-1} and then s_i. Cuts: just before the first stated step (j = 0), after each in-order stated hop
(j = 1..), and the natural end of thinking (used for the natural-end agreement check S1).
"""
from __future__ import annotations

import re

NAME = re.compile(r"\b([A-Z][a-z]{4})\b")


def restated_mask(lines: list, cards: dict, listing: list) -> list:
    pos = {a: i for i, a in enumerate(listing)}
    info = []
    for ln in lines:
        names = [n for n in NAME.findall(ln) if n in cards or n in cards.values()]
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
    return mask


def cuts(thinking: str, chain: list, k: int, cards: dict, listing: list) -> list:
    """-> list of (label, char_offset, j). Offsets index into thinking; the prefix is thinking[:offset]."""
    lines = thinking.split("\n")
    mask = restated_mask(lines, cards, listing)
    ends, acc = [], 0
    for ln in lines:
        acc += len(ln)
        ends.append(acc)          # offset of the end of this line (before its newline)
        acc += 1
    starts = [e - len(ln) for e, ln in zip(ends, lines)]
    hop_line = {}
    for i in range(1, k + 1):
        a, b = chain[i - 1], chain[i]
        for li, ln in enumerate(lines):
            if not mask[li] and a in ln and b in ln and ln.index(a) < ln.index(b):
                hop_line[i] = li
                break
    out = []
    j, prev = 0, -1
    if 1 in hop_line:
        out.append(("j0", max(0, starts[hop_line[1]] - 1), 0))
    while j + 1 in hop_line and hop_line[j + 1] >= prev:
        j += 1
        prev = hop_line[j]
        out.append((f"j{j}", ends[prev], j))
    out.append(("natural_end", len(thinking), j))
    # drop duplicate offsets (two hops on one line): keep the larger j
    best = {}
    for lab, off, jj in out:
        if lab == "natural_end" or off not in best or jj > best[off][2]:
            best[off if lab != "natural_end" else -1] = (lab, off, jj)
    return sorted(best.values(), key=lambda t: (t[1], t[2], t[0] == "natural_end"))
