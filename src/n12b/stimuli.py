"""Note 12b stimuli: pointer-chasing families (n12.generate, unchanged) + EXTERNALLY SUPPLIED thinking prefixes.

Every item is one prompt ending in a forced answer:

    <effort low system><user: task><|message_model|><|content_thinking|>THINKING<|end_message|>
    <|message_model|><|content_text|>ANSWER: Box

and the scored quantity is the next-token distribution over the 40 candidate names (first tokens are unique per
family, invariant I4 of n12.generate). The thinking-to-answer boundary is byte-identical to the one the model
produced in 96/96 pilot traces (design/budget_design_analysis.json).

THINKING is written by us, in the model's observed step format ("Move i: A -> B."). Conditions:

  FULL     header + steps 1..j, all correct                  remaining hops r = k - j, r in {0,1,2,3}
  HEADER   header only (j = 0)                               r = k     (no supplied progress)
  STATE    header + "Done j of k moves. Now at s_j."         r in {1,2} (last state, no history)
  WRONG    FULL, but step j goes s_{j-1} -> D (a decoy)      r in {1,2} (incorrect intermediate state)
  IRREL    header + task-neutral lines, token-length matched to FULL r=2   r = k (length without state)

Oracle fields (chain, decoy chain, positions) are stored for OFFLINE scoring and never rendered.
"""
from __future__ import annotations

from n12 import generate, render
from n12.core import make_rng, sha256_text

NAMESPACE = "n12b-v1"
VAL_NAMESPACE = "n12b-v1-val"
K_LEVELS = (4, 8)
FULL_R = (0, 1, 2, 3)
STATE_R = (1, 2)
WRONG_R = (1, 2)
IRREL_MATCH_R = 2
EFFORT = "low"
WINDOW = 3            # on-chain window extends to s_{k+WINDOW} (overshoot) and d_{r+WINDOW} (decoy chain)
THINK_OPEN = "<|message_model|><|content_thinking|>"
BOUNDARY = "<|end_message|><|message_model|><|content_text|>"
ANSWER_PREFIX = "ANSWER: Box"

FILLER = (
    "Follow each card carefully.",
    "Each move goes to the box that the card names.",
    "Keep track of the move count.",
    "Check each card against the list.",
    "Do not skip any move.",
    "Watch out for similar names.",
    "Stay with the listed cards only.",
    "One card per move.",
)


SHORT_PAD = ("Careful.", "Keep going.", "Check again.", "Next.", "Stay careful here.")


def header(start: str, k: int) -> str:
    return f"Need start at {start} and move {k} times."


def step_line(i: int, a: str, b: str) -> str:
    return f"Move {i}: {a} -> {b}."


def full_thinking(chain: list, k: int, j: int) -> str:
    return "\n".join([header(chain[0], k)] + [step_line(i, chain[i - 1], chain[i]) for i in range(1, j + 1)])


def state_thinking(chain: list, k: int, j: int) -> str:
    return f"{header(chain[0], k)}\nDone {j} of {k} moves. Now at {chain[j]}."


def wrong_thinking(chain: list, k: int, j: int, decoy: str) -> str:
    lines = [header(chain[0], k)] + [step_line(i, chain[i - 1], chain[i]) for i in range(1, j)]
    lines.append(step_line(j, chain[j - 1], decoy))
    return "\n".join(lines)


def irrelevant_thinking(chain: list, k: int, target_tokens: int, ntok, rng) -> str:
    """Header + task-neutral lines (no box names, no state), token count within +-2 of target_tokens.
    Deterministic given rng. ntok(text) -> int counts tokens of the full thinking text."""
    order = list(FILLER)
    rng.shuffle(order)
    best = None
    # greedy fill cycling through the shuffled sentences, then try every drop-one variant to hit the target
    lines, i = [header(chain[0], k)], 0
    while ntok("\n".join(lines)) < target_tokens:
        lines.append(order[i % len(order)])
        i += 1
    variants = [lines] + [lines[:t] + lines[t + 1:] for t in range(1, len(lines))]
    candidates = ["\n".join(v + ([pad] if pad else [])) for v in variants for pad in ("",) + SHORT_PAD]
    for c in candidates:
        d = abs(ntok(c) - target_tokens)
        if best is None or d < best[0]:
            best = (d, c)
    if best[0] > 2:
        raise ValueError(f"could not length-match filler to {target_tokens} tokens (best diff {best[0]})")
    return best[1]


def render_item(user_prompt: str, thinking: str) -> str:
    return render.prompt_cot(user_prompt, EFFORT) + THINK_OPEN + thinking + BOUNDARY + ANSWER_PREFIX


def cycle_order(f) -> list:
    """Node ids around the start cycle: position i holds pi^i(start)."""
    out = [f.start]
    while True:
        nxt = f.perm[out[-1]]
        if nxt == f.start:
            return out
        out.append(nxt)


def pick_decoy(f, k: int, r: int, rng) -> int:
    """Decoy D on the start cycle at position p with p >= k + WINDOW + 1 and p + r + WINDOW <= L - 1, so the
    decoy chain d_0..d_{r+WINDOW} is disjoint from the true window s_0..s_{k+WINDOW} and never wraps."""
    cyc = cycle_order(f)
    lo, hi = k + WINDOW + 1, len(cyc) - 1 - r - WINDOW
    if hi < lo:
        raise ValueError("cycle too short for a disjoint decoy chain")
    return cyc[rng.randint(lo, hi)]


def build_family_items(f, ntok, pool_first: dict) -> list:
    names = f.names
    items = []
    rng = make_rng("n12b", f.family_id, "prefixes")
    first_ids = {n: pool_first[n] for n in names}
    for k in K_LEVELS:
        user = f.prompt(k)
        win = [names[i] for i in f.chain(k + WINDOW)]          # s_0 .. s_{k+WINDOW}

        def mk(cond, r, j, thinking, decoy=None):
            rendered = render_item(user, thinking)
            rec = {"item_id": f"{f.family_id}-k{k:02d}-{cond}-r{r}", "family_id": f.family_id, "k": k,
                   "condition": cond, "r": r, "j": j, "thinking": thinking, "prompt": rendered,
                   "prompt_sha256": sha256_text(rendered), "n_tokens": None,
                   "oracle": {"chain_window": win, "target": win[k], "supplied_state": win[j],
                              "progress_origin_index": j},
                   "candidate_first_ids": first_ids}
            if decoy is not None:
                dch = [names[decoy]]
                for _ in range(r + WINDOW):
                    dch.append(names[f.perm[names.index(dch[-1])]])
                rec["oracle"]["decoy_chain"] = dch
                rec["oracle"]["decoy_target"] = dch[r]
                rec["oracle"]["supplied_state"] = dch[0]
            return rec

        for r in FULL_R:
            items.append(mk("FULL", r, k - r, full_thinking(win, k, k - r)))
        items.append(mk("HEADER", k, 0, full_thinking(win, k, 0)))
        for r in STATE_R:
            items.append(mk("STATE", r, k - r, state_thinking(win, k, k - r)))
        for r in WRONG_R:
            d = pick_decoy(f, k, r, rng)
            items.append(mk("WRONG", r, k - r, wrong_thinking(win, k, k - r, names[d]), decoy=d))
        target_len = ntok(full_thinking(win, k, k - IRREL_MATCH_R))
        items.append(mk("IRREL", k, 0, irrelevant_thinking(win, k, target_len, ntok, rng)))
    return items


def make_families(namespace: str, n: int, pool: list) -> list:
    return [generate.make_family(namespace, i, pool) for i in range(n)]
