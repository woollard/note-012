"""Write n12b/PREFIX-EXAMPLES.md from the built stimuli (one family, every condition; one self-generated cut).
  python3 -I tools/write_prefix_examples.py
"""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(ROOT, "n12b/n12b_stimuli.json")))
fam = S["main"][0]["family_id"]
PURPOSE = {
    "FULL": "Correct full reasoning prefix (j of k steps written). r = 0 is the copy control; r = 2 is the primary cell.",
    "HEADER": "Task header only: no supplied progress (r = k).",
    "STATE": "Last correct intermediate state without the preceding steps. Competing explanation addressed: the depth effect depends on the written step history (pattern continuation, counting from 'Move i:' labels) rather than on the current state.",
    "WRONG": "Deliberately incorrect intermediate state: the last step points to a decoy box D whose chain is disjoint from the true chain. Competing explanation addressed: apparent progress is recomputation from the prompt rather than advancing from the supplied state. Text-following answer = D advanced r hops; prompt-correct answer = s_k.",
    "IRREL": "Header + task-neutral lines with no box names or states, token-length matched (+-2) to FULL r = 2. Competing explanation addressed: effects come from thinking-block length or format (extra positions, filler computation) rather than from the supplied state.",
}
lines = ["# Note 12b prefix examples", "", f"Family `{fam}`, k = 8 (the k = 4 items are analogous). Generated from `n12b/n12b_stimuli.json` "
         f"(sha256 `{S['sha256'][:12]}`). Each prompt ends with the native boundary `<|end_message|><|message_model|><|content_text|>ANSWER: Box`; "
         "the scored quantity is the next-token distribution over the 40 candidate names. Oracle fields are never rendered.", ""]
for it in [i for i in S["main"] if i["family_id"] == fam and i["k"] == 8]:
    o = it["oracle"]
    lines += [f"## {it['condition']}, r = {it['r']} (j = {it['j']})", "", PURPOSE[it["condition"]], "", "```text", it["thinking"], "```", "",
              f"- Supplied state: `{o['supplied_state']}`; prompt-correct target s_k: `{o['target']}`"
              + (f"; text-following target: `{o['decoy_target']}`" if "decoy_target" in o else ""),
              f"- Prompt tokens: {it['n_tokens']}", ""]
s = next(x for x in S["self"] if x["cut"] == "j2" and x["k"] == 8)
th = s["prompt"].split("<|content_thinking|>", 1)[1].split("<|end_message|>", 1)[0]
lines += ["## SELF (arm C2, secondary): the model's own pilot trace cut after hop 2", "",
          f"Source `{s['source_item']}`, generated at P = {s['source_P']}; k = {s['k']}, j = {s['j']}, r = {s['r']}. Last 400 characters of the prefix:", "",
          "```text", th[-400:], "```", "",
          "Externally supplied prefixes (FULL, STATE, WRONG, IRREL, HEADER) test what internal depth does with reasoning text that *we* wrote; "
          "SELF prefixes test it on reasoning the model wrote itself. Claims are kept separate (protocol section 6)."]
open(os.path.join(ROOT, "n12b/PREFIX-EXAMPLES.md"), "w").write("\n".join(lines) + "\n")
print("ok")
