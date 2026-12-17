"""Independent second oracle: re-derives answers by PARSING THE RENDERED PROMPT TEXT only.

It shares no code with generate.py beyond the standard library, so a bug in the
generator's internal representation (perm/order/names) cannot silently agree with itself.
"""
from __future__ import annotations

import re

CARD_RE = re.compile(r"^Box ([A-Z][a-z]+)'s card names Box ([A-Z][a-z]+)\.$", re.M)
START_RE = re.compile(r"Start at Box ([A-Z][a-z]+)\.")
K_RE = re.compile(r"Number of moves to make: (\d+)\.")
N_RE = re.compile(r"A row of (\d+) boxes")


def parse(prompt: str):
    cards = dict(CARD_RE.findall(prompt))
    start = START_RE.search(prompt).group(1)
    k = int(K_RE.search(prompt).group(1))
    n = int(N_RE.search(prompt).group(1))
    return cards, start, k, n


def solve(prompt: str):
    cards, start, k, n = parse(prompt)
    if len(cards) != n:
        raise ValueError(f"expected {n} cards, parsed {len(cards)}")
    if sorted(cards.values()) != sorted(cards.keys()):
        raise ValueError("cards are not a permutation of the boxes")
    path = [start]
    for _ in range(k):
        path.append(cards[path[-1]])
    return path[-1], path
