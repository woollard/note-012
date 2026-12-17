"""Record offline shared-forward vs direct-forward discrepancies on the tiny model (same setup as the unit test).
  USE_HUB_KERNELS=NO .venv-bench/bin/python -I tools/report_shared_forward_tiny.py > n12b/offline_shared_forward_check.json
"""
import json, os, sys
import torch, transformers
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from n12b import shared_forward as sf  # noqa: E402
TINY = os.path.join(ROOT, "local/offline-bench/tiny")
cfg = transformers.AutoConfig.from_pretrained(TINY)
base = transformers.AutoModelForMultimodalLM.from_pretrained(TINY, config=cfg, dtype=torch.float32)
g0 = torch.Generator().manual_seed(7)
with torch.no_grad():
    for n, p in base.named_parameters():
        if "message" in n:
            p.copy_(torch.randn(p.shape, generator=g0) * 0.5)
m16 = transformers.AutoModelForMultimodalLM.from_pretrained(TINY, config=cfg, dtype=torch.bfloat16)
m16.load_state_dict({k: v.to(torch.bfloat16) for k, v in base.state_dict().items()})
g = torch.Generator().manual_seed(1)
seqs = [torch.randint(0, 200000, (1, n), generator=g) for n in (17, 300, 1100)]
cands = list(range(1000, 1040))
out = {}
for name, m in (("fp32", base), ("bf16", m16)):
    m.eval()
    rows = []
    for ids in seqs:
        sh = sf.shared_forward(m, ids, max_p=5)
        for p in range(1, 6):
            c = sf.compare(sh["logits"][p], sf.direct_forward(m, ids, p), cands)
            rows.append({"len": ids.shape[1], "P": p, **c})
        rows.append({"len": ids.shape[1], "exit_spread_max_abs_logit_P1_vs_P5":
                     (sh["logits"][5] - sh["logits"][1]).abs().max().item()})
    cmp = [r for r in rows if "P" in r]
    out[name] = {"max_abs_logit": max(r["max_abs_logit"] for r in cmp), "max_tv": max(r["tv"] for r in cmp),
                 "max_abs_norm_logprob": max(r["max_abs_norm_logprob"] for r in cmp),
                 "argmax_equal": sum(r["argmax_equal"] for r in cmp), "n": len(cmp),
                 "bitwise_equal": sum(r["bitwise_equal"] for r in cmp), "rows": rows}
print(json.dumps(out, indent=1))
