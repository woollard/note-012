"""Adversarial tests for Note 12b: chain-offset scorer, pre-registered statistics, stimulus builder, validator.

  python3 -I -m unittest tests.test_n12b        (scorer/stats: stdlib only)
  .venv/bin/python -I -m unittest tests.test_n12b   (adds builder + validator tests; needs the tokenizer)
"""
import copy
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from n12b import score, stats  # noqa: E402

try:
    import tokenizers  # noqa: F401
    HAVE_TOK = True
except ImportError:
    HAVE_TOK = False

NAMES = [f"N{c}{d}xx".capitalize()[:5] for c in "abcdefgh" for d in "abcde"]  # 40 distinct 5-letter names


def mk_item(cond="FULL", k=4, r=2, cycle_full=True):
    """Synthetic item: chain window = NAMES[0..k+3]; supplied state at j = k - r (HEADER/IRREL: j = 0)."""
    j = 0 if cond in ("HEADER", "IRREL") else k - r
    win = NAMES[: k + score.WINDOW + 1]
    it = {"item_id": f"x-{cond}-{k}-{r}", "family_id": "fam", "k": k, "r": r, "j": j, "condition": cond,
          "oracle": {"chain_window": win, "target": win[k], "supplied_state": win[j], "progress_origin_index": j},
          "candidate_first_ids": {n: i for i, n in enumerate(NAMES)}}
    if cond == "WRONG":
        d = NAMES[20: 20 + r + score.WINDOW + 1]
        it["oracle"].update({"decoy_chain": d, "decoy_target": d[r], "supplied_state": d[0]})
    return it


def peaked(name, top=0.0, rest=-12.0):
    return {n: (top if n == name else rest) for n in NAMES}


class TestScorer(unittest.TestCase):
    def test_categories_standard(self):
        it = mk_item(k=4, r=2)        # j = 2: s2 supplied, s4 target
        exp = {NAMES[0]: "BACKTRACK", NAMES[1]: "BACKTRACK", NAMES[2]: "STAY", NAMES[3]: "ADVANCE",
               NAMES[4]: "TARGET", NAMES[5]: "OVERSHOOT", NAMES[7]: "OVERSHOOT", NAMES[30]: "OFF_CHAIN"}
        for n, c in exp.items():
            self.assertEqual(score.score_row(it, peaked(n))["category"], c, n)

    def test_far_cycle_position_is_off_chain_not_overshoot(self):
        # on a 40-cycle every box is "ahead" somewhere; only s_{k+1..k+WINDOW} may count as overshoot
        it = mk_item(k=4, r=2)
        self.assertEqual(score.score_row(it, peaked(NAMES[8]))["category"], "OFF_CHAIN")
        self.assertEqual(score.classify_std(NAMES[39], it["oracle"], 2), ("OFF_CHAIN", None))

    def test_progress_and_target_unconditional(self):
        it = mk_item(k=4, r=2)
        cases = {NAMES[2]: (0.0, 0.0, 0.0), NAMES[3]: (0.5, 1.0, 0.0), NAMES[4]: (1.0, 1.0, 1.0),
                 NAMES[5]: (1.0, 1.0, 0.0), NAMES[30]: (0.0, 0.0, 0.0), NAMES[0]: (0.0, 0.0, 0.0)}
        for n, (q, adv, tgt) in cases.items():
            r = score.score_row(it, peaked(n))
            self.assertEqual((r["progress"], r["adv1"], r["target"]), (q, adv, tgt), n)

    def test_scoring_audit_partition_and_bounds(self):
        rng = random.Random(9)
        for cond, k, r in (("FULL", 4, 2), ("FULL", 8, 3), ("FULL", 8, 1), ("HEADER", 4, 4), ("STATE", 8, 2), ("WRONG", 8, 2)):
            it = mk_item(cond, k, r)
            for n in NAMES:   # every candidate falls in exactly one category; credit only for forward on-chain
                o = score._row_outcomes(n, it)
                cats = score.WRG if cond == "WRONG" else score.STD
                self.assertIn(o["category"], cats)
                if cond != "WRONG":
                    self.assertTrue(0.0 <= o["progress"] <= 1.0)
                    if o["category"] in ("STAY", "BACKTRACK", "OFF_CHAIN"):
                        self.assertEqual(o["progress"], 0.0)
                        self.assertEqual(o["target"], 0.0)
                    if o["category"] == "OVERSHOOT":
                        self.assertEqual((o["progress"], o["progress_strict"], o["target"]), (1.0, 0.0, 0.0))
                    else:
                        self.assertEqual(o["progress"], o["progress_strict"])
            lp = {n: rng.uniform(-8, 0) for n in NAMES}
            res = score.score_row(it, lp)
            self.assertAlmostEqual(sum(res["p_category"].values()), 1.0, places=9)

    def test_overshoot_never_beats_target(self):
        it = mk_item(k=4, r=2)
        t, o = score.score_row(it, peaked(NAMES[4])), score.score_row(it, peaked(NAMES[6]))
        self.assertGreaterEqual(t["progress"], o["progress"])
        self.assertGreater(t["target"], o["target"])
        self.assertGreater(t["progress_strict"], o["progress_strict"])

    def test_r0_copy_control(self):
        it = mk_item(k=4, r=0)
        r = score.score_row(it, peaked(NAMES[4]))
        self.assertEqual(r["category"], "TARGET")
        self.assertIsNone(r["progress"])
        self.assertIsNone(r["adv1"])
        self.assertEqual(score.score_row(it, peaked(NAMES[5]))["category"], "OVERSHOOT")

    def test_header_origin_is_start(self):
        it = mk_item("HEADER", k=4, r=4)
        self.assertEqual(score.score_row(it, peaked(NAMES[0]))["category"], "STAY")
        self.assertEqual(score.score_row(it, peaked(NAMES[2]))["progress"], 0.5)

    def test_tie_resolved_conservatively(self):
        it = mk_item(k=4, r=2)
        lp = peaked(NAMES[4])
        lp[NAMES[30]] = 0.0
        r = score.score_row(it, lp)
        self.assertTrue(r["tie"])
        self.assertEqual(r["category"], "OFF_CHAIN")
        self.assertAlmostEqual(r["p_expect"]["target"], 0.5, places=3)

    def test_exec_fail(self):
        it = mk_item()
        bad_nan = peaked(NAMES[4]); bad_nan[NAMES[0]] = float("nan")
        bad_inf = peaked(NAMES[4]); bad_inf[NAMES[0]] = float("-inf")
        missing = peaked(NAMES[4]); del missing[NAMES[0]]
        extra = peaked(NAMES[4]); extra["Zzzzz"] = 0.0
        for lp in (bad_nan, bad_inf, missing, extra, None):
            self.assertEqual(score.score_row(it, lp)["status"], "EXEC_FAIL")
        self.assertEqual(score.score_row(it, peaked(NAMES[4]), structural_ok=False)["status"], "EXEC_FAIL")

    def test_format_flag_kept(self):
        it = mk_item()
        lp = {n: math.log(0.5 / 40) for n in NAMES}     # total mass 0.5 on candidates
        lp[NAMES[4]] = math.log(0.3)
        r = score.score_row(it, lp)
        self.assertEqual(r["status"], "FORMAT_FLAG")
        self.assertEqual(r["category"], "TARGET")

    def test_probability_weighted(self):
        it = mk_item(k=8, r=3)
        rng = random.Random(3)
        lp = {n: rng.uniform(-6, 0) for n in NAMES}
        r = score.score_row(it, lp)
        self.assertAlmostEqual(sum(r["p_category"].values()), 1.0, places=9)
        z = sum(math.exp(v) for v in lp.values())
        self.assertAlmostEqual(r["p_expect"]["target"], math.exp(lp[NAMES[8]]) / z, places=9)
        q = sum(math.exp(lp[NAMES[5 + a]]) * min(a, 3) / 3 for a in range(1, 7)) / z
        self.assertAlmostEqual(r["p_expect"]["progress"], q, places=9)

    def test_wrong_condition(self):
        it = mk_item("WRONG", k=4, r=2)
        d = it["oracle"]["decoy_chain"]
        exp = {d[0]: "FOLLOW_STAY", d[1]: "FOLLOW_ADVANCE", d[2]: "FOLLOW_TARGET", d[3]: "FOLLOW_OVERSHOOT",
               NAMES[4]: "PROMPT_TARGET", NAMES[2]: "TRUE_PATH_OTHER", NAMES[35]: "OTHER"}
        for n, c in exp.items():
            self.assertEqual(score.score_row(it, peaked(n))["category"], c, n)
        r = score.score_row(it, peaked(NAMES[4]))
        self.assertEqual((r["override"], r["follow_progress"], r["target"]), (1.0, 0.0, 1.0))

    def test_wrong_overlap_rejected(self):
        it = mk_item("WRONG", k=4, r=2)
        it["oracle"]["decoy_chain"][3] = NAMES[1]
        with self.assertRaises(ValueError):
            score.score_row(it, peaked(NAMES[4]))

    def test_repeated_window_rejected(self):
        it = mk_item()
        it["oracle"]["chain_window"][6] = NAMES[0]
        with self.assertRaises(ValueError):
            score.score_row(it, peaked(NAMES[4]))


def synth_rows(n_fam, rates, seed=1):
    rng = random.Random(seed)
    rows = []
    for f in range(n_fam):
        for i in range(2):
            u = rng.random()
            for P, p in rates.items():
                y = 1.0 if u < p else 0.0
                rows.append({"family_id": f"f{f:03d}", "item_id": f"f{f:03d}-{i}", "P": P, "target": y, "progress": y})
    return rows


class TestStats(unittest.TestCase):
    def test_holm(self):
        adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["c"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)

    def test_classify(self):
        self.assertEqual(stats.classify(0.2, (0.12, 0.28), 0.001), "MEANINGFUL_INCREASE")
        self.assertEqual(stats.classify(0.05, (0.02, 0.08), 0.01), "SMALL_NONZERO_INCREASE")
        self.assertEqual(stats.classify(0.06, (0.01, 0.12), 0.02), "INCREASE_UNCERTAIN_SIZE")
        self.assertEqual(stats.classify(0.01, (-0.04, 0.06), 0.5), "BOUNDED_NULL")
        self.assertEqual(stats.classify(0.03, (-0.05, 0.11), 0.3), "INCONCLUSIVE")
        self.assertEqual(stats.classify(-0.15, (-0.22, -0.11), 0.001), "MEANINGFUL_DECREASE")

    def test_family_weights_and_pairing(self):
        rows = synth_rows(10, {1: 0.0, 3: 1.0, 5: 1.0})
        self.assertEqual(stats.family_diffs(rows, "target", 3, 1), [1.0] * 10)
        self.assertEqual(stats.family_diffs(rows, "target", 0, 0, weights=stats.QUAD), [0.5] * 10)
        # an item missing one P is dropped, not imputed
        rows = [r for r in rows if not (r["item_id"] == "f000-0" and r["P"] == 1)]
        self.assertEqual(len(stats.family_diffs(rows, "target", 3, 1)), 10)

    def test_primary_null_and_effect(self):
        null = stats.primary_analysis(synth_rows(128, {1: 0.2, 3: 0.2, 5: 0.2}))
        self.assertEqual(null["study_verdict"], "BOUNDED_NULL")
        eff = stats.primary_analysis(synth_rows(128, {1: 0.05, 3: 0.25, 5: 0.45}))
        self.assertEqual(eff["study_verdict"], "MEANINGFUL_EFFECT")
        peak = stats.primary_analysis(synth_rows(128, {1: 0.05, 3: 0.40, 5: 0.10}))
        self.assertTrue(peak["privileged_P3"]["target"]["privileged_P3"])
        self.assertFalse(eff["privileged_P3"]["target"]["privileged_P3"])

    def test_study_verdict_taxonomy(self):
        sv = stats.study_verdict
        eq = {"a": "BOUNDED_NULL", "b": "SMALL_NONZERO_INCREASE", "c": "BOUNDED_NULL", "d": "BOUNDED_NULL"}
        self.assertEqual(sv(eq)["label"], "BOUNDED_NULL")
        # three equivalent + one inconclusive is NOT a global bounded null: it is mixed
        self.assertEqual(sv(dict(eq, d="INCONCLUSIVE"))["label"], "MIXED")
        self.assertEqual(sv(dict(eq, d="INCREASE_UNCERTAIN_SIZE"))["label"], "MIXED")
        self.assertEqual(sv({k: "INCONCLUSIVE" for k in eq})["label"], "INCONCLUSIVE")
        m = sv(dict(eq, a="MEANINGFUL_INCREASE", d="INCONCLUSIVE"))
        self.assertEqual((m["label"], m["complete"]), ("MEANINGFUL_EFFECT", False))
        self.assertEqual(m["inconclusive"], ["d"])
        self.assertEqual(sv(dict(eq, a="MEANINGFUL_DECREASE"))["meaningful"], {"a": "MEANINGFUL_DECREASE"})

    def test_deterministic(self):
        d = [random.Random(5).gauss(0, 1) for _ in range(50)]
        self.assertEqual(stats.boot_ci(d), stats.boot_ci(d))
        self.assertEqual(stats.sign_flip_p(d), stats.sign_flip_p(d))


@unittest.skipUnless(HAVE_TOK, "tokenizers not installed (use .venv)")
class TestBuilderAndValidator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.S = json.load(open(os.path.join(ROOT, "n12b/n12b_stimuli.json")))

    def test_build_is_deterministic(self):
        from tokenizers import Tokenizer
        from n12b import stimuli
        tok = Tokenizer.from_file(os.path.join(ROOT, "local/tokenizer/tokenizer.json"))
        ntok = lambda s: len(tok.encode(s, add_special_tokens=False).ids)  # noqa: E731
        pool = json.load(open(os.path.join(ROOT, "data/namepool-v1.json")))["names"]
        first = {e["name"]: e["ids"][0] for e in pool}
        f = stimuli.make_families(stimuli.NAMESPACE, 1, pool)[0]
        a = stimuli.build_family_items(f, ntok, first)
        b = stimuli.build_family_items(f, ntok, first)
        self.assertEqual([x["prompt_sha256"] for x in a], [x["prompt_sha256"] for x in b])
        frozen = [x["prompt_sha256"] for x in self.S["main"] if x["family_id"] == f.family_id]
        self.assertEqual(len(frozen), 20)
        self.assertEqual([x["prompt_sha256"] for x in a], frozen)

    def _run_validator(self, S):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(S, fh)
        env = dict(os.environ, N12B_STIMULI=fh.name)
        p = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "tools/validate_n12b_stimuli.py")],
                           capture_output=True, text=True, env=env)
        os.unlink(fh.name)
        return p.returncode, json.loads(p.stdout)

    def small(self):
        S = copy.deepcopy(self.S)
        core = sorted({i["family_id"] for i in S["main"] if not i.get("supplement")})[:2]
        sup = sorted({i["family_id"] for i in S["main"] if i.get("supplement")})[:2]
        S["main"] = [i for i in S["main"] if i["family_id"] in core + sup]
        S["self"] = S["self"][:20]
        S["val"] = S["val"][:6]
        return S

    def test_clean_small_passes(self):
        code, rep = self._run_validator(self.small())
        self.assertEqual(code, 0, rep["failures"])

    def mutate(self, fn, tag):
        S = self.small()
        fn(S)
        code, rep = self._run_validator(S)
        self.assertEqual(code, 1)
        self.assertIn(tag, rep["failures"], rep["failures"])

    def test_detects_wrong_oracle_target(self):
        def f(S):
            it = next(i for i in S["main"] if i["condition"] == "FULL" and i["r"] == 2)
            it["oracle"]["target"] = it["oracle"]["chain_window"][3]
        self.mutate(f, "oracle_chain")

    def test_detects_false_step_in_full(self):
        def f(S):
            it = next(i for i in S["main"] if i["condition"] == "FULL" and i["r"] == 1 and i["k"] == 4)
            lines = it["thinking"].split("\n")
            other = next(n for n in it["candidate_first_ids"] if n not in it["thinking"])
            a = lines[-1].split(": ")[1].split(" -> ")[0]
            lines[-1] = f"Move 3: {a} -> {other}."
            new = "\n".join(lines)
            it["prompt"] = it["prompt"].replace(it["thinking"], new)
            it["thinking"] = new
        self.mutate(f, "step_truth")

    def test_detects_target_leak(self):
        def f(S):
            it = next(i for i in S["main"] if i["condition"] == "STATE")
            new = it["thinking"] + f" Maybe {it['oracle']['target']}."
            it["prompt"] = it["prompt"].replace(it["thinking"], new)
        self.mutate(f, "state_format")

    def test_detects_state_in_irrelevant_prefix(self):
        def f(S):
            it = next(i for i in S["main"] if i["condition"] == "IRREL")
            nm = it["oracle"]["chain_window"][2]
            it["prompt"] = it["prompt"].replace(it["thinking"], it["thinking"] + f"\nRemember {nm}.")
        self.mutate(f, "irrel_has_state")

    def test_detects_supplement_imbalance(self):
        def f(S):
            S["main"] = [i for i in S["main"] if not (i.get("supplement") and i["r"] == 0 and i["k"] == 8)]
        self.mutate(f, "supplement_cells")

    def test_detects_bad_suffix(self):
        def f(S):
            S["main"][0]["prompt"] = S["main"][0]["prompt"].replace("ANSWER: Box", "ANSWER:")
        self.mutate(f, "bad_suffix")


if __name__ == "__main__":
    unittest.main()
