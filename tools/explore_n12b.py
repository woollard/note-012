"""POST HOC exploratory analysis of the Note 12b records (run-20261125T153834Z). Not pre-registered.

  python3 -I tools/explore_n12b.py > runs/n12b/exploratory/EXPLORATORY-TABLES.json

Reads only existing records (frozen stimuli, raw_c1.jsonl, raw_c2.jsonl). The frozen analysis (ANALYSIS.json),
primary verdict, results manifest and commit 4387900 are untouched. No model calls.

Offsets: a = (chain index of the argmax) - j, where j is the supplied state's index and r = k - j remains.
Exact bins (all observations stay in the denominator):
  BACKTRACK (a < 0) | STAY (a = 0, r > 0) | ADV1 / ADV2 / ADV3+ (0 < a < r) | TARGET (a = r) |
  OVERSHOOT (r < a <= r + 3) | OFF_CHAIN (not in s_0..s_{k+3}, or beyond the window)
For WRONG items the same bins are computed along the decoy chain d_0 (= supplied D) .. d_{r+3}, plus PROMPT_TARGET
(s_k), TRUE_PATH (other s_i) and OTHER.
"""
import collections
import json
import math
import os
import re
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from n12b import score as frozen_score  # noqa: E402  (frozen scorer: its tie rule defines the selected answer)
RUN = os.path.join(ROOT, "runs/n12b/run-20261125T153834Z")
PS = (1, 2, 3, 4, 5)
S = json.load(open(os.path.join(ROOT, "n12b/n12b_stimuli.json")))
ITEMS = {i["item_id"]: i for i in S["main"] + S["self"]}
CARD = re.compile(r"^Box ([A-Z][a-z]+)'s card names Box ([A-Z][a-z]+)\.$", re.M)


def load(fn):
    out = {}
    for ln in open(os.path.join(RUN, fn)):
        d = json.loads(ln)
        out[d["item_id"]] = {r["P"]: r for r in d["rows"]}
    return out


C1, C2 = load("raw_c1.jsonl"), load("raw_c2.jsonl")


def norm(lp):
    m = max(lp.values())
    z = m + math.log(sum(math.exp(v - m) for v in lp.values()))
    return {n: math.exp(v - z) for n, v in lp.items()}


_CUR = {}


def argmax(lp, it=None):
    """Selected answer exactly as the frozen scorer defines it (exact ties -> lowest-credit tied candidate)."""
    it = it or _CUR["it"]
    s = frozen_score.score_row(it, lp)
    return s["pred"], s["tie"]


def offset_std(name, it):
    win, j, r = it["oracle"]["chain_window"], it["oracle"]["progress_origin_index"], it["r"]
    if name not in win:
        return None
    a = win.index(name) - j
    return a if a <= r + 3 else None


def bin_std(a, r):
    if a is None:
        return "OFF_CHAIN"
    if a < 0:
        return "BACKTRACK"
    if a == r:
        return "TARGET"
    if a == 0:
        return "STAY"
    if a < r:
        return "ADV1" if a == 1 else "ADV2" if a == 2 else "ADV3+"
    return "OVERSHOOT"


def bin_wrong(name, it):
    o, r = it["oracle"], it["r"]
    d = o["decoy_chain"]
    if name in d:
        a = d.index(name)
        return "D_STAY" if a == 0 else ("D_TARGET" if a == r else f"D_ADV{a}" if a < r else "D_OVERSHOOT"), a
    if name == o["target"]:
        return "PROMPT_TARGET", None
    if name in o["chain_window"]:
        return "TRUE_PATH", None
    return "OTHER", None


BINS = ["BACKTRACK", "STAY", "ADV1", "ADV2", "ADV3+", "TARGET", "OVERSHOOT", "OFF_CHAIN"]


def cell_key(it):
    return f"{it['condition']}|k{it['k']}|r{it['r']}" if it["condition"] in ("HEADER", "IRREL") else f"{it['condition']}|r{it['r']}"


# ----------------------------------------------------------------------------- 1. exact advancement distributions
def exact_distributions():
    tab = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    ties = collections.Counter()
    for iid, rows in C1.items():
        it = ITEMS[iid]
        if it["condition"] == "WRONG":
            continue
        _CUR["it"] = it
        for P in PS:
            nm, tie = argmax(rows[P]["first_logprobs"])
            ties[P] += tie
            b = bin_std(offset_std(nm, it), it["r"])
            tab[cell_key(it)][P][b] += 1
            if it["condition"] == "FULL":
                tab[f"FULL|k{it['k']}|r{it['r']}"][P][b] += 1
    out = {}
    for key, byP in sorted(tab.items()):
        out[key] = {}
        for P in PS:
            c = byP[P]
            n = sum(c.values())
            out[key][P] = {"n": n, **{b: c[b] for b in BINS}, **{f"{b}_rate": round(c[b] / n, 4) for b in BINS}}
    return out, dict(ties)


# ----------------------------------------------------------------------------- 2. trajectories
def traj_class(seq):
    """seq: offsets (int, or None for off-chain) at P=1..5. Classes are about argmax positions only."""
    if all(x == seq[0] for x in seq):
        return "STABLE"
    if any(x is None for x in seq):
        return "OTHER_NONMONOTONIC (involves off-chain)"
    d = [b - a for a, b in zip(seq, seq[1:])]
    ups, downs = sum(1 for x in d if x > 0), sum(1 for x in d if x < 0)
    if downs == 0:
        return "SINGLE_FORWARD_THEN_STABLE" if ups == 1 else "SUCCESSIVE_FORWARD"
    first_up = next((i for i, x in enumerate(d) if x > 0), None)
    first_down = next(i for i, x in enumerate(d) if x < 0)
    if first_up is not None and first_up < first_down:
        return "FORWARD_THEN_REVERSAL"
    return "OTHER_NONMONOTONIC"


def trajectories():
    res, examples = {}, {}
    for key, sel in (("FULL|r1", ("FULL", 1)), ("FULL|r2", ("FULL", 2)), ("FULL|r3", ("FULL", 3)),
                     ("STATE|r1", ("STATE", 1)), ("STATE|r2", ("STATE", 2))):
        cnt, pat = collections.Counter(), collections.Counter()
        for iid, rows in C1.items():
            it = ITEMS[iid]
            if (it["condition"], it["r"]) != sel:
                continue
            _CUR["it"] = it
            seq = [offset_std(argmax(rows[P]["first_logprobs"])[0], it) for P in PS]
            c = traj_class(seq)
            cnt[c] += 1
            pat[tuple("x" if a is None else a for a in seq)] += 1
            ex = examples.setdefault(key, {})
            if c not in ex:
                o = it["oracle"]
                ex[c] = {"item_id": iid, "offsets_P1_to_P5": ["off" if a is None else a for a in seq],
                         "names_P1_to_P5": [argmax(rows[P]["first_logprobs"])[0] for P in PS],
                         "supplied_state": o["supplied_state"], "target": o["target"], "k": it["k"], "j": it["j"]}
        n = sum(cnt.values())
        res[key] = {"n": n, "classes": {c: {"n": v, "rate": round(v / n, 4)} for c, v in cnt.most_common()},
                    "top_patterns": [{"offsets_P1_to_P5": list(p), "n": v} for p, v in pat.most_common(10)]}
    return res, examples


# ----------------------------------------------------------------------------- 3. probability mass along the chain
def mass_along_chain():
    out = {}
    for cond, rset in (("FULL", (1, 2, 3)), ("STATE", (1, 2))):
        for r in rset:
            key = f"{cond}|r{r}"
            out[key] = {}
            for P in PS:
                acc = collections.defaultdict(list)
                rank_t, tgt_gt_stay, exp_off = [], [], []
                for iid, rows in C1.items():
                    it = ITEMS[iid]
                    if (it["condition"], it["r"]) != (cond, r):
                        continue
                    q = norm(rows[P]["first_logprobs"])
                    win, j = it["oracle"]["chain_window"], it["oracle"]["progress_origin_index"]
                    on = 0.0
                    eo = 0.0
                    for a in range(-j, r + 4):
                        m = q.get(win[j + a], 0.0)
                        acc[a].append(m)
                        on += m
                        eo += a * m
                    acc["off"].append(1 - on)
                    exp_off.append(eo / on if on > 0 else None)
                    order = sorted(q, key=q.get, reverse=True)
                    rank_t.append(order.index(it["oracle"]["target"]) + 1)
                    tgt_gt_stay.append(q[it["oracle"]["target"]] > q[win[j]])
                out[key][P] = {"mean_mass_by_offset": {str(a): round(st.mean(v), 5) for a, v in sorted(acc.items(), key=lambda t: (t[0] == "off", t[0] if t[0] != "off" else 0))},
                               "median_mass_target": round(st.median(acc[r]), 6),
                               "mean_mass_target": round(st.mean(acc[r]), 5),
                               "target_rank_median": st.median(rank_t), "target_in_top2": round(sum(x <= 2 for x in rank_t) / len(rank_t), 4),
                               "target_in_top3": round(sum(x <= 3 for x in rank_t) / len(rank_t), 4),
                               "target_mass_exceeds_stay": round(sum(tgt_gt_stay) / len(tgt_gt_stay), 4),
                               "mean_expected_offset_on_chain": round(st.mean(x for x in exp_off if x is not None), 4), "n": len(rank_t)}
    # paired change in target mass across P within item (primary cell)
    paired = {}
    for a, b in ((1, 3), (3, 5), (1, 5)):
        d = []
        for iid, rows in C1.items():
            it = ITEMS[iid]
            if (it["condition"], it["r"]) != ("FULL", 2):
                continue
            qa, qb = norm(rows[a]["first_logprobs"]), norm(rows[b]["first_logprobs"])
            t = it["oracle"]["target"]
            d.append(qb[t] - qa[t])
        paired[f"P{a}->P{b}"] = {"mean_change_target_mass": round(st.mean(d), 6), "median": round(st.median(d), 6),
                                "share_items_increase": round(sum(x > 0 for x in d) / len(d), 4), "n": len(d)}
    return out, paired


# ----------------------------------------------------------------------------- 4. STATE vs FULL, competing factors
def listing_pos(it, name):
    lst = [a for a, _ in CARD.findall(it["prompt"])]
    return lst.index(name)


def state_vs_full():
    out = {}
    rows_out = []
    for iid, rows in C1.items():
        it = ITEMS[iid]
        if it["condition"] not in ("FULL", "STATE") or it["r"] not in (1, 2):
            continue
        o = it["oracle"]
        need = o["supplied_state"]       # the card that must be read next: "Box <s_j>'s card names ..."
        think_tok = it["n_tokens"]
        _CUR["it"] = it
        for P in PS:
            nm, _ = argmax(rows[P]["first_logprobs"])
            q = norm(rows[P]["first_logprobs"])
            rows_out.append({"cond": it["condition"], "r": it["r"], "k": it["k"], "P": P, "fam": it["family_id"],
                             "target": int(nm == o["target"]), "stay": int(nm == need),
                             "p_target": q[o["target"]], "p_stay": q[need],
                             "card_pos": listing_pos(it, need), "n_tokens": think_tok})
    # by condition x r x k x P
    grp = collections.defaultdict(list)
    for r in rows_out:
        grp[(r["cond"], r["r"], r["k"], r["P"])].append(r)
    out["by_cond_r_k_P"] = {f"{c}|r{r}|k{k}|P{P}": {"n": len(v), "target": round(st.mean(x["target"] for x in v), 4),
                                                   "stay": round(st.mean(x["stay"] for x in v), 4),
                                                   "mean_p_target": round(st.mean(x["p_target"] for x in v), 4),
                                                   "mean_prompt_tokens": round(st.mean(x["n_tokens"] for x in v), 1)}
                            for (c, r, k, P), v in sorted(grp.items())}
    # listing position of the needed card (identical across conditions within family): accuracy by tercile
    terc = {}
    for c in ("FULL", "STATE"):
        for P in (1, 3, 5):
            v = [x for x in rows_out if x["cond"] == c and x["r"] == 1 and x["P"] == P]
            for lo, hi, lab in ((0, 13, "early"), (13, 27, "middle"), (27, 40, "late")):
                w = [x for x in v if lo <= x["card_pos"] < hi]
                terc[f"{c}|r1|P{P}|needed_card_{lab}"] = {"n": len(w), "target": round(st.mean(x["target"] for x in w), 4)}
    out["r1_by_needed_card_listing_position"] = terc
    # family-paired STATE - FULL difference at r=1 (same family, k, needed state and target)
    pair = {}
    for P in PS:
        f = {(x["fam"], x["k"]): x for x in rows_out if x["cond"] == "FULL" and x["r"] == 1 and x["P"] == P}
        s = {(x["fam"], x["k"]): x for x in rows_out if x["cond"] == "STATE" and x["r"] == 1 and x["P"] == P}
        keys = sorted(set(f) & set(s))
        both = collections.Counter((f[k]["target"], s[k]["target"]) for k in keys)
        pair[P] = {"n_pairs": len(keys), "STATE_minus_FULL_target": round(st.mean(s[k]["target"] - f[k]["target"] for k in keys), 4),
                   "FULL_correct_STATE_correct": both[(1, 1)], "FULL_only": both[(1, 0)], "STATE_only": both[(0, 1)], "neither": both[(0, 0)]}
    out["r1_paired_STATE_vs_FULL"] = pair
    # surface features of the two prefixes (from the stimulus records)
    ex_f = next(i for i in S["main"] if i["condition"] == "FULL" and i["r"] == 1 and i["k"] == 4)
    ex_s = next(i for i in S["main"] if i["condition"] == "STATE" and i["r"] == 1 and i["family_id"] == ex_f["family_id"] and i["k"] == 4)
    out["surface_features"] = {
        "FULL_r1_k4_last_line": ex_f["thinking"].split("\n")[-1], "STATE_r1_k4_last_line": ex_s["thinking"].split("\n")[-1],
        "prompt_tokens_mean": {f"{c}|r1|k{k}": round(st.mean(i["n_tokens"] for i in S["main"] if i["condition"] == c and i["r"] == 1 and i["k"] == k), 1)
                               for c in ("FULL", "STATE") for k in (4, 8)},
        "differences": ["history (steps 1..j-1 present only in FULL)", "prefix length (FULL longer, grows with k)",
                        "explicit move count ('Done j of k moves') only in STATE", "final-line wording ('Move j: a -> s_j.' vs 'Now at s_j.')",
                        "the supplied name is the last token-span before the boundary in both; in FULL it is preceded by '->' and the previous state"],
    }
    return out


# ----------------------------------------------------------------------------- 5. incorrect-state dependence
def wrong_state():
    out = {}
    for r in (1, 2):
        out[f"r{r}"] = {}
        for P in PS:
            mass = collections.defaultdict(list)
            sel = collections.Counter()
            ent = []
            for iid, rows in C1.items():
                it = ITEMS[iid]
                if (it["condition"], it["r"]) != ("WRONG", r):
                    continue
                _CUR["it"] = it
                o = it["oracle"]
                q = norm(rows[P]["first_logprobs"])
                d = o["decoy_chain"]
                for a in range(0, r + 1):
                    mass[f"d{a}"].append(q[d[a]])
                mass["prompt_target_s_k"].append(q[o["target"]])
                true_supplied = o["chain_window"][it["j"]]
                mass["correct_state_s_j"].append(q[true_supplied])
                mass["previous_state_s_j-1"].append(q[o["chain_window"][it["j"] - 1]])
                ent.append(-sum(p * math.log(p) for p in q.values() if p > 0))
                sel[bin_wrong(argmax(rows[P]["first_logprobs"])[0], it)[0]] += 1
            n = sum(sel.values())
            out[f"r{r}"][P] = {"n": n, "selected": dict(sel), "mean_mass": {k: round(st.mean(v), 5) for k, v in mass.items()},
                               "median_entropy_nats": round(st.median(ent), 4)}
    return out


# ----------------------------------------------------------------------------- 6. convergence vs behaviour
def convergence():
    out = {}
    for key, sel in (("FULL|r2", ("FULL", 2)), ("FULL|r1", ("FULL", 1)), ("STATE|r1", ("STATE", 1))):
        grp = collections.defaultdict(lambda: collections.defaultdict(list))
        for iid, rows in C1.items():
            it = ITEMS[iid]
            if (it["condition"], it["r"]) != sel:
                continue
            _CUR["it"] = it
            seq = [offset_std(argmax(rows[P]["first_logprobs"])[0], it) for P in PS]
            r = it["r"]
            final = bin_std(seq[-1], r)
            if final == "TARGET":
                g = "correct_at_P5"
            elif all(x == 0 for x in seq):
                g = "stable_stay"
            elif seq[-1] is not None and seq[-1] > 0:
                g = "advanced_by_P5"
            else:
                g = "other"
            for P in (2, 3, 4, 5):
                rw = rows[P]
                grp[g][f"kl_P{P}_vs_P{P-1}"].append(rw.get("kl_prev_exit_fullvocab"))
                grp[g][f"cos_P{P}_vs_P{P-1}"].append(rw.get("core_cos_prev"))
        out[key] = {g: {"n": len(v["kl_P2_vs_P1"]), **{m: round(st.median(x for x in vals if x is not None), 5) for m, vals in v.items()}}
                    for g, v in grp.items()}
    return out


# ----------------------------------------------------------------------------- 1b. self-generated + no-progress conditions
def self_exact():
    tab = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for iid, rows in C2.items():
        it = ITEMS[iid]
        _CUR["it"] = it
        rb = "r0" if it["r"] == 0 else "r1" if it["r"] == 1 else "r2" if it["r"] == 2 else "r3-4" if it["r"] <= 4 else "r5+"
        for P in PS:
            b = bin_std(offset_std(argmax(rows[P]["first_logprobs"])[0], it), it["r"])
            tab[f"SELF|src{it['source_P']}|{rb}"][P][b] += 1
            tab[f"SELF|all|{rb}"][P][b] += 1
    return {k: {P: {"n": sum(v[P].values()), **{b: v[P][b] for b in BINS}} for P in PS} for k, v in sorted(tab.items())}


def start_mass():
    """HEADER / IRREL (supplied state = start, r = k): mean mass at each hop from the start."""
    out = {}
    for cond in ("HEADER", "IRREL"):
        for k in (4, 8):
            out[f"{cond}|k{k}"] = {}
            for P in PS:
                acc = collections.defaultdict(list)
                for iid, rows in C1.items():
                    it = ITEMS[iid]
                    if (it["condition"], it["k"]) != (cond, k):
                        continue
                    q = norm(rows[P]["first_logprobs"])
                    win = it["oracle"]["chain_window"]
                    on = 0.0
                    for a in range(0, k + 4):
                        acc[a].append(q[win[a]])
                        on += q[win[a]]
                    acc["off"].append(1 - on)
                out[f"{cond}|k{k}"][P] = {str(a): round(st.mean(v), 4) for a, v in acc.items()}
    return out


def self_name_presence():
    """Competing explanation for C2: the model's own prefix may already name the target (e.g. a restated listing
    or a drafted plan). Split C2 r>=1 accuracy by whether the target name occurs anywhere in the prefix."""
    out = collections.defaultdict(lambda: collections.Counter())
    for iid, rows in C2.items():
        it = ITEMS[iid]
        if it["r"] < 1:
            continue
        _CUR["it"] = it
        pre = it["prompt"].split("<|content_thinking|>", 1)[1].split("<|end_message|>", 1)[0]
        has = it["oracle"]["target"] in pre
        for P in (1, 3, 5):
            hit = argmax(rows[P]["first_logprobs"])[0] == it["oracle"]["target"]
            out[f"P{P}|target_named_in_prefix={has}"]["n"] += 1
            out[f"P{P}|target_named_in_prefix={has}"]["target"] += hit
    return {k: {"n": v["n"], "target": v["target"], "rate": round(v["target"] / v["n"], 4)} for k, v in sorted(out.items())}


# ----------------------------------------------------------------------------- reconciliation
def reconcile():
    prim = [iid for iid in C1 if ITEMS[iid]["condition"] == "FULL" and ITEMS[iid]["r"] == 2]
    fams = {ITEMS[i]["family_id"] for i in prim}
    def cat(it, nm):
        a = offset_std(nm, it)
        b = bin_std(a, it["r"])
        return {"ADV1": "ADVANCE", "ADV2": "ADVANCE", "ADV3+": "ADVANCE"}.get(b, b)
    mats = {}
    for a, b in ((1, 3), (3, 5), (1, 2), (3, 4), (4, 5)):
        m = collections.Counter()
        for iid in prim:
            it = ITEMS[iid]
            _CUR["it"] = it
            m[f"{cat(it, argmax(C1[iid][a]['first_logprobs'])[0])}->{cat(it, argmax(C1[iid][b]['first_logprobs'])[0])}"] += 1
        mats[f"P{a}->P{b}"] = {"total": sum(m.values()), **dict(m.most_common())}
    counts = collections.Counter((ITEMS[i]["condition"], ITEMS[i]["r"], bool(ITEMS[i].get("supplement"))) for i in C1)
    return {"primary_cell_items": len(prim), "primary_cell_families": len(fams), "items_per_family": collections.Counter(collections.Counter(ITEMS[i]["family_id"] for i in prim).values()),
            "c1_items_total": len(C1), "c2_items_total": len(C2), "c1_rows_total": 5 * len(C1),
            "items_by_condition_r_supplement": {f"{c}|r{r}|{'supp' if s else 'core'}": v for (c, r, s), v in sorted(counts.items())},
            "transition_matrices_primary_cell": mats}


def main():
    ed, ties = exact_distributions()
    tr, ex = trajectories()
    mass, paired = mass_along_chain()
    out = {"POST_HOC": "Exploratory, not pre-registered. Frozen outcomes in ANALYSIS.json are unchanged.",
           "source_run": "runs/n12b/run-20261125T153834Z", "stimuli_sha256": S["sha256"],
           "reconciliation": reconcile(), "argmax_ties_by_P": ties,
           "1_exact_advancement": ed, "2_trajectories": tr, "2_trajectory_examples": ex,
           "3_mass_along_chain": mass, "3_paired_target_mass_change_FULL_r2": paired,
           "1b_self_generated_exact": self_exact(), "1c_start_state_mass": start_mass(),
           "1d_self_target_named_in_prefix": self_name_presence(),
           "4_state_vs_full": state_vs_full(), "5_wrong_state": wrong_state(), "6_convergence": convergence()}
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
