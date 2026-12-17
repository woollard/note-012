"""Write SIMULATED raw outputs in the runner's format, to test the analysis end to end (never real data).

  python3 -I tools/simulate_n12b_outputs.py OUT_DIR SCENARIO      SCENARIO in {null, effect, peak, broken_copy}

Each item x P gets 40 candidate log-probs: a peaked distribution whose argmax is drawn from a scenario-specific
categorical model over chain offsets (shared item latent -> matched observations across P).
"""
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET_R2 = {"null": {p: 0.25 for p in range(1, 6)}, "effect": {1: 0.05, 2: 0.15, 3: 0.25, 4: 0.35, 5: 0.45},
             "peak": {1: 0.05, 2: 0.15, 3: 0.40, 4: 0.20, 5: 0.10}, "broken_copy": {p: 0.25 for p in range(1, 6)}}


def main():
    out, scen = sys.argv[1], sys.argv[2]
    S = json.load(open(os.path.join(ROOT, "n12b", "n12b_stimuli.json")))
    rng = random.Random(4)
    os.makedirs(out, exist_ok=True)
    lines = []
    for it in S["main"]:
        rows = []
        o, r = it["oracle"], it["r"]
        win = o["chain_window"]
        j = o["progress_origin_index"]
        u = rng.random()
        for P in range(1, 6):
            v = min(1.0, max(0.0, u + rng.gauss(0, 0.08)))
            if it["condition"] == "WRONG":
                pick = o["decoy_chain"][min(r, 1)] if v < 0.7 else o["target"]
            elif r == 0:
                pick = win[j] if (scen != "broken_copy" or P != 5) else win[j + 2]
            else:
                t = TARGET_R2[scen][P] if r == 2 else 0.6
                if v < 0.05:
                    pick = rng.choice([n for n in it["candidate_first_ids"] if n not in win])
                elif v < 0.05 + t:
                    pick = win[j + r]
                elif v < 0.9:
                    pick = win[j + 1] if r > 1 else win[j]
                else:
                    pick = win[j]
            lp = {n: -9.0 + rng.random() for n in it["candidate_first_ids"]}
            lp[pick] = -0.05
            z = math.log(sum(math.exp(x) for x in lp.values()))
            rows.append({"item_id": it["item_id"], "P": P, "first_logprobs": {n: x - z - 0.02 for n, x in lp.items()},
                         "structural_ok": True})
        lines.append({"item_id": it["item_id"], "prompt_sha256": it["prompt_sha256"], "session": "sim", "rows": rows})
    with open(os.path.join(out, "raw_c1.jsonl"), "w") as f:
        for ln in lines:
            f.write(json.dumps(ln) + "\n")
    json.dump({"C0": {"pass": True}}, open(os.path.join(out, "results.json"), "w"))
    print(len(lines))


if __name__ == "__main__":
    main()
