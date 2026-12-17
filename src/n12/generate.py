"""Pointer-chasing families for Note 12 (Candidate A, revised design r2).

A *family* is one random permutation pi over N nonce-named boxes, a start box S on a
long cycle, and a shuffled card listing. Items within a family differ ONLY in the
numeral k ("Number of moves to make: k."), whose token length is constant
(" k" -> ["Ġ", "k"] for k < 1000 in the Inkling tokenizer; verified by tools/check_tokens.py).

Invariants (validated by generate.validate_family and tests/):
  I1  pi is a permutation of the N boxes with no fixed points.
  I2  S lies on a cycle of length >= cycle_min (default 2*k_max + 1 = 33 for k_max = 16),
      so pi^k(S) for k <= k_max never wraps and periodicity gives no shortcut.
  I3  The answer position in the listing is not predictable from k (shuffled listing;
      answer-position balance audited across families by tools/probe_shortcuts.py).
  I4  Within each family all N names have distinct first tokens (enables exact
      candidate-restricted scoring from one next-token distribution).
  I5  The prompt text is identical across k except for the numeral.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .core import make_rng, sha256_text

DEFAULT_N = 40
DEFAULT_K_MAX = 16
PROMPT_VERSION = "p1"

INSTRUCTION = (
    "A row of {n} boxes each holds one card naming another box.\n\n"
    "{cards}\n\n"
    "Start at Box {start}. Open the box you are in and move to the box its card names. "
    "Repeat this until you have made the required number of moves.\n"
    "Number of moves to make: {k}.\n"
    "Which box are you in after the last move?\n\n"
    'End your response with a final line of the form "ANSWER: Box <name>".'
)


@dataclass
class Family:
    family_id: str
    names: list            # box names, index = node id
    perm: list             # perm[i] = j  means box i's card names box j
    start: int
    order: list            # listing order of card lines (node ids)
    cycle_len: int
    meta: dict = field(default_factory=dict)

    def cards_text(self) -> str:
        return "\n".join(f"Box {self.names[i]}'s card names Box {self.names[self.perm[i]]}." for i in self.order)

    def prompt(self, k: int) -> str:
        return INSTRUCTION.format(n=len(self.names), cards=self.cards_text(), start=self.names[self.start], k=k)

    def chain(self, k: int) -> list:
        """Node ids s_0..s_k (s_0 = start)."""
        s = [self.start]
        for _ in range(k):
            s.append(self.perm[s[-1]])
        return s


def _pick_names(pool: list, n: int, rng) -> list:
    """n names with pairwise-distinct first token ids and no doubled syllable (e.g. 'Babab')."""
    chosen, used_first = [], set()
    idx = list(range(len(pool)))
    rng.shuffle(idx)
    for i in idx:
        e = pool[i]
        nm = e["name"]
        if nm[:2].lower() == nm[2:4].lower():
            continue
        if e["ids"][0] in used_first:
            continue
        chosen.append(nm)
        used_first.add(e["ids"][0])
        if len(chosen) == n:
            return chosen
    raise ValueError("name pool exhausted")


def _perm_with_long_cycle(n: int, cycle_min: int, rng):
    """Random fixed-point-free permutation whose cycle containing node 0 has length >= cycle_min.
    The start node is node 0 before relabelling; relabelling happens via the shuffled name assignment."""
    L = rng.randint(cycle_min, n)
    if n - L == 1:  # a single leftover node would be a fixed point
        L = n if rng.random() < 0.5 or L - 1 < cycle_min else L - 1
    nodes = list(range(n))
    rng.shuffle(nodes)
    perm = [None] * n
    cyc = nodes[:L]
    for a, b in zip(cyc, cyc[1:] + cyc[:1]):
        perm[a] = b
    rest = nodes[L:]
    # remaining nodes: random cycles of length >= 2 (no fixed points)
    while rest:
        m = len(rest) if len(rest) <= 3 else rng.randint(2, len(rest) - 2)
        c, rest = rest[:m], rest[m:]
        for a, b in zip(c, c[1:] + c[:1]):
            perm[a] = b
    start = cyc[0]
    return perm, start, L


def make_family(namespace: str, index: int, pool: list, n: int = DEFAULT_N, k_max: int = DEFAULT_K_MAX,
                cycle_min: int | None = None) -> Family:
    cycle_min = cycle_min if cycle_min is not None else 2 * k_max + 1
    if cycle_min > n:
        raise ValueError(f"cycle_min {cycle_min} > n {n}")
    rng = make_rng("n12", namespace, "family", index)
    names = _pick_names(pool, n, rng)
    perm, start, L = _perm_with_long_cycle(n, cycle_min, rng)
    order = list(range(n))
    rng.shuffle(order)
    fam = Family(family_id=f"{namespace}-{index:04d}", names=names, perm=perm, start=start, order=order,
                 cycle_len=L, meta={"n": n, "k_max": k_max, "cycle_min": cycle_min, "prompt_version": PROMPT_VERSION})
    validate_family(fam, pool_first_ids={e["name"]: e["ids"][0] for e in pool})
    return fam


def cycle_length_of(perm: list, start: int) -> int:
    x, L = perm[start], 1
    while x != start:
        x, L = perm[x], L + 1
    return L


def validate_family(f: Family, pool_first_ids: dict | None = None) -> None:
    n = len(f.names)
    assert sorted(f.perm) == list(range(n)), "I1: not a permutation"
    assert all(f.perm[i] != i for i in range(n)), "I1: fixed point"
    assert len(set(f.names)) == n
    assert cycle_length_of(f.perm, f.start) == f.cycle_len >= f.meta["cycle_min"], "I2: start cycle too short"
    assert sorted(f.order) == list(range(n))
    if pool_first_ids is not None:
        firsts = [pool_first_ids[nm] for nm in f.names]
        assert len(set(firsts)) == n, "I4: duplicate first tokens"
    base = f.prompt(1)
    for k in (2, 8, 16):
        p = f.prompt(k)
        assert p.replace(f"Number of moves to make: {k}.", "Number of moves to make: 1.") == base, "I5"


def item(f: Family, k: int) -> dict:
    """Serializable item record. 'answer' and 'chain' are oracle fields, never rendered to the model."""
    p = f.prompt(k)
    ch = f.chain(k)
    return {
        "item_id": f"{f.family_id}-k{k:02d}",
        "family_id": f.family_id,
        "k": k,
        "prompt": p,
        "prompt_sha256": sha256_text(p),
        "answer": f.names[ch[-1]],
        "chain": [f.names[i] for i in ch],
        "candidates": list(f.names),
    }
