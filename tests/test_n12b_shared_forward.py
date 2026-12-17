"""Offline verification of the shared forward on a tiny random-weight Inkling2Loop (real layer layout, loop range
and attention pattern; tiny widths). Needs torch + transformers 5.24.0 (.venv-bench).

  .venv-bench/bin/python -I -m unittest discover -s tests -p 'test_n12b_shared_forward.py'

Checks, for P = 1..5, fp32 and bf16, several sequence lengths (including > the sliding window):
  * shared-forward exit p == independent full forward at P = p (fp32: max |logit diff| <= 1e-5; bf16: <= the
    pre-registered GPU tolerances), argmax identical;
  * exits genuinely differ across p (the test is not vacuous);
  * structural count: 6 + 12*5 + 6*5 = 96 decoder-layer visits; the config's loop_num_passes is ignored.
"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
TINY = os.path.join(ROOT, "local/offline-bench/tiny")

try:
    import torch
    import transformers
    HAVE = transformers.__version__ == "5.24.0" and os.path.isdir(TINY)
except ImportError:
    HAVE = False

TOL = json.load(open(os.path.join(ROOT, "n12b", "acceptance_criteria.json")))


@unittest.skipUnless(HAVE, "needs torch + transformers 5.24.0 and the tiny model")
class TestSharedForwardTiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from n12b import shared_forward as sf
        cls.sf = sf
        torch.manual_seed(0)
        cfg = transformers.AutoConfig.from_pretrained(TINY)
        # Random init leaves the cross-pass message path near zero (weights ~0.016), so all P would look alike and
        # the equality test would be vacuous. Strengthen the message gates and message queries (seeded) so that
        # passes genuinely differ, then derive the bf16 model from the same fp32 weights.
        base = transformers.AutoModelForMultimodalLM.from_pretrained(TINY, config=cfg, dtype=torch.float32)
        g0 = torch.Generator().manual_seed(7)
        with torch.no_grad():
            for n, prm in base.named_parameters():
                if "message" in n:
                    prm.copy_(torch.randn(prm.shape, generator=g0) * 0.5)
        base.eval()
        cls.models = {torch.float32: base}
        m16 = transformers.AutoModelForMultimodalLM.from_pretrained(TINY, config=cfg, dtype=torch.bfloat16)
        m16.load_state_dict({k: v.to(torch.bfloat16) for k, v in base.state_dict().items()})
        m16.eval()
        cls.models[torch.bfloat16] = m16
        g = torch.Generator().manual_seed(1)
        V = cfg.text_config.vocab_size if hasattr(cfg, "text_config") else cfg.vocab_size
        cls.seqs = [torch.randint(0, min(V, 200000), (1, n), generator=g) for n in (17, 300, 1100)]
        cls.cands = list(range(1000, 1040))

    def check(self, dt, tol_logit):
        m = self.models[dt]
        for ids in self.seqs:
            sh = self.sf.shared_forward(m, ids, max_p=5)
            prev = None
            for p in range(1, 6):
                d = self.sf.direct_forward(m, ids, p)
                c = self.sf.compare(sh["logits"][p], d, self.cands)
                self.assertLessEqual(c["max_abs_logit"], tol_logit, (dt, ids.shape, p, c))
                if c["direct_margin"] >= TOL["argmax_margin_min"]:
                    self.assertTrue(c["argmax_equal"], (dt, ids.shape, p, c))
                if prev is not None:
                    self.assertGreater((sh["logits"][p] - prev).abs().max().item(), 1e-2, "exits identical: vacuous")
                prev = sh["logits"][p]

    def test_fp32_exact(self):
        self.check(torch.float32, 1e-5)

    def test_bf16_within_gpu_tolerance(self):
        self.check(torch.bfloat16, TOL["max_abs_logit"])

    def test_structure_and_config_independence(self):
        m = self.models[torch.float32]
        ids = self.seqs[1]
        counts = []
        self.sf.set_passes(m, 1)                     # config says 1; shared forward must still run 5 passes
        a = self.sf.shared_forward(m, ids, max_p=5, counter=counts)
        self.assertEqual(len(counts), 96)
        self.assertEqual(sum(1 for c in counts if c.startswith("core@")), 60)
        self.sf.set_passes(m, 4)
        b = self.sf.shared_forward(m, ids, max_p=5)
        for p in range(1, 6):
            self.assertTrue(torch.equal(a["logits"][p], b["logits"][p]))

    def test_direct_forward_really_changes_passes(self):
        m = self.models[torch.float32]
        visits = []
        hooks = [lay.register_forward_hook(lambda *_: visits.append(1)) for lay in self.sf.parts(m)[0].layers]
        try:
            for p in (1, 3, 5):
                visits.clear()
                self.sf.direct_forward(m, self.seqs[0], p)
                self.assertEqual(len(visits), 12 + 12 * p)
        finally:
            for h in hooks:
                h.remove()


if __name__ == "__main__":
    unittest.main()
