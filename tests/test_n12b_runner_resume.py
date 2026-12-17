"""Offline end-to-end test of the Note 12b runner's interruption recovery on the tiny model (CPU).
Needs torch + transformers 5.24.0 (.venv-bench) and an up-to-date n12b/MANIFEST-n12b-v1.json.

  USE_HUB_KERNELS=NO .venv-bench/bin/python -I -m unittest discover -s tests -p 'test_n12b_runner_resume.py'

Scenario: session A runs (--small: 10 main items, 5 self items). A "preemption" leaves 6 complete item lines, one
exact duplicate and one truncated line, and no C2 file. Session B resumes: it must accept 6, drop the duplicate and
the partial line, recompute exactly the 4 missing main items and all 5 self items, rerun C0, and leave each item
exactly once. A conflicting duplicate and a previous session without a C0 pass must both be refused.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY = os.path.join(ROOT, "local/offline-bench/tiny")
RUNNER = os.path.join(ROOT, "n12b/run_n12b.py")
try:
    import torch  # noqa: F401
    import transformers
    HAVE = transformers.__version__ == "5.24.0" and os.path.isdir(TINY)
except ImportError:
    HAVE = False


def run(outdir, resume=None):
    cmd = [sys.executable, "-I", RUNNER, "--out", os.path.join(outdir, "results.json"), "--deadline-epoch",
           str(time.time() + 3000), "--device", "cpu", "--local-model", TINY, "--small"]
    cmd += ["--resume-dir", resume or os.path.join(outdir, "no-resume")]
    env = dict(os.environ, USE_HUB_KERNELS="NO")
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    R = json.load(open(os.path.join(outdir, "results.json"))) if os.path.exists(os.path.join(outdir, "results.json")) else {}
    return p.returncode, R


def lines(p):
    return [json.loads(l) for l in open(p)]


@unittest.skipUnless(HAVE, "needs torch + transformers 5.24.0 and the tiny model")
class TestRunnerResume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.A = os.path.join(cls.tmp, "A")
        os.makedirs(cls.A)
        cls.rcA, cls.RA = run(cls.A)

    def make_resume(self, name, mutate=None, prev_results=None):
        d = os.path.join(self.tmp, name)
        os.makedirs(d)
        src = open(os.path.join(self.A, "raw_c1.jsonl")).read().splitlines()
        keep = src[:6] + [src[0], src[6][: len(src[6]) // 2]]      # 6 complete, 1 exact duplicate, 1 partial
        if mutate:
            keep = mutate(keep)
        open(os.path.join(d, "raw_c1.jsonl"), "w").write("\n".join(keep) + "\n")
        R = prev_results or self.RA
        json.dump(R, open(os.path.join(d, "results.json"), "w"))
        return d

    def test_session_a(self):
        self.assertEqual(self.rcA, 0, self.RA.get("fatal"))
        self.assertTrue(self.RA["C0"]["pass"])
        self.assertTrue(self.RA["integrity"]["ok"])
        self.assertTrue(self.RA["tokenizer_check"]["ok"])
        L = lines(os.path.join(self.A, "raw_c1.jsonl"))
        self.assertEqual(len(L), 10)
        self.assertTrue(all(sorted(r["P"] for r in ln["rows"]) == [1, 2, 3, 4, 5] for ln in L))

    def test_resume_accepts_complete_and_recomputes_only_missing(self):
        res = self.make_resume("resB")
        B = os.path.join(self.tmp, "B")
        os.makedirs(B)
        rc, RB = run(B, res)
        self.assertEqual(rc, 0, RB.get("fatal"))
        rep = RB["resume"]["C1"]
        self.assertEqual((rep["accepted"], rep["duplicates_identical"], rep["dropped_unparseable"]), (6, 1, 1))
        self.assertEqual(RB["execution"]["C1"], {"items_total": 10, "resumed": 6, "to_run": 4})
        self.assertEqual(RB["execution"]["C2"]["to_run"], 5)
        self.assertTrue(RB["C0"]["pass"])                       # C0 reran in the new session
        self.assertNotEqual(RB["session"], self.RA["session"])
        LB = lines(os.path.join(B, "raw_c1.jsonl"))
        ids = [ln["item_id"] for ln in LB]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 10)
        LA = {ln["item_id"]: ln for ln in lines(os.path.join(self.A, "raw_c1.jsonl"))}
        for ln in LB[:6]:
            self.assertEqual(ln, LA[ln["item_id"]])              # resumed records are byte-identical
            self.assertEqual(ln["session"], self.RA["session"])
        for ln in LB[6:]:
            self.assertEqual(ln["session"], RB["session"])
            # recomputed items reproduce session A's readouts exactly (deterministic CPU forward)
            self.assertEqual(ln["rows"], LA[ln["item_id"]]["rows"])

    def test_conflicting_duplicate_is_fatal(self):
        def mutate(keep):
            d = json.loads(keep[6])
            d["rows"][0]["first_logprobs"] = {k: v - 0.5 for k, v in d["rows"][0]["first_logprobs"].items()}
            keep[6] = json.dumps(d)
            return keep
        res = self.make_resume("resC", mutate=mutate)
        C = os.path.join(self.tmp, "C")
        os.makedirs(C)
        rc, RC = run(C, res)
        self.assertNotEqual(rc, 0)
        self.assertIn("conflicting duplicate", RC.get("fatal", ""))

    def test_resume_refused_without_c0_pass(self):
        prev = dict(self.RA, C0=dict(self.RA["C0"], **{"pass": False}))
        res = self.make_resume("resD", prev_results=prev)
        D = os.path.join(self.tmp, "D")
        os.makedirs(D)
        rc, RD = run(D, res)
        self.assertNotEqual(rc, 0)
        self.assertIn("resume refused", RD.get("fatal", ""))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
