"""End-to-end test of the pre-registered analysis on SIMULATED runner outputs (tools/simulate_n12b_outputs.py)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECT = {"null": ("BOUNDED_NULL", True, False), "effect": ("MEANINGFUL_EFFECT", True, False),
          "peak": ("MEANINGFUL_EFFECT", True, True), "broken_copy": (None, False, None)}


class TestAnalysisOnSimulatedOutputs(unittest.TestCase):
    def run_scenario(self, scen):
        d = tempfile.mkdtemp()
        subprocess.run([sys.executable, "-I", os.path.join(ROOT, "tools/simulate_n12b_outputs.py"), d, scen],
                       check=True, capture_output=True)
        p = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "tools/analyze_n12b.py"), d],
                           check=True, capture_output=True, text=True)
        return json.loads(p.stdout)

    def test_scenarios(self):
        for scen, (verdict, valid, priv) in EXPECT.items():
            with self.subTest(scen=scen):
                A = self.run_scenario(scen)
                self.assertEqual(A["gates"]["primary_valid"], valid)
                if not valid:
                    self.assertIn("validity gate failed", A["claims"][0])
                    continue
                self.assertEqual(A["primary"]["study_verdict"], verdict)
                self.assertEqual(A["primary"]["privileged_P3"]["target"]["privileged_P3"], priv)
                self.assertIn("externally supplied", A["claims"][0])
                self.assertTrue(any("BEHAVIOURAL" in c for c in A["claims"]))
                pr = A["secondary"]["prediction_revision"]["P1->P3"]
                self.assertAlmostEqual(pr["net"], pr["target_incorrect_to_correct"] - pr["target_correct_to_incorrect"], places=3)

    def test_duplicate_item_record_is_fatal(self):
        d = tempfile.mkdtemp()
        subprocess.run([sys.executable, "-I", os.path.join(ROOT, "tools/simulate_n12b_outputs.py"), d, "null"],
                       check=True, capture_output=True)
        p = os.path.join(d, "raw_c1.jsonl")
        first = open(p).readline()
        with open(p, "a") as f:
            f.write(first)
        r = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "tools/analyze_n12b.py"), d], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("duplicate item record", r.stderr)


if __name__ == "__main__":
    unittest.main()
