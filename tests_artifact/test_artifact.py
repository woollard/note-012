"""Tests of this public artifact (written for publication; NOT part of the pre-registered protocol).

  python3 -m unittest discover -s tests_artifact -v

The original pre-registered implementation has its own frozen tests in tests/ (see README, "Tests").
"""
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiment"))
import run_gpu  # noqa: E402

PY = [sys.executable]


def run(*args, timeout=600):
    return subprocess.run(PY + [str(ROOT / args[0]), *args[1:]], cwd=ROOT, capture_output=True, text=True,
                          timeout=timeout)


def tracked_files():
    if (ROOT / ".git").exists():
        out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True,
                             text=True).stdout.split()
        return [ROOT / f for f in out]
    skip = {".git", "runs", "local", "__pycache__", ".venv"}
    return [p for p in ROOT.rglob("*") if p.is_file() and not (set(p.relative_to(ROOT).parts[:-1]) & skip)]


class TestReproduction(unittest.TestCase):
    def test_reproduce_fast_all_match(self):
        p = run("analysis/reproduce_note.py", "--fast")
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-2000:])
        self.assertTrue(p.stdout.rstrip().endswith("ALL MATCH"))
        self.assertIn("progress-P3-P1-ci95-upper", p.stdout)        # the documented misprint is reported

    def test_integrity(self):
        p = run("analysis/verify_integrity.py")
        self.assertEqual(p.returncode, 0, p.stdout[-3000:])

    def test_regenerate_without_tokenizer(self):
        p = run("analysis/regenerate_stimuli.py")
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-2000:])
        self.assertIn("723/723", p.stdout)

    def test_rescore_identical(self):
        with tempfile.TemporaryDirectory() as d:
            p = run("analysis/rescore.py", "--out", d)
            self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
            self.assertIn("IDENTICAL", p.stdout)
            with open(Path(d) / "scored_rows.csv") as f:
                self.assertEqual(sum(1 for _ in f) - 1, 21535)

    def test_examples(self):
        for args in (["examples/inspect_item.py"], ["examples/inspect_item.py", "pilot-v1-0000-k02-srcP1-j0"],
                     ["examples/inspect_item.py", "n12b-v1-0000-k08-WRONG-r2"], ["examples/contextual_controls.py"]):
            p = run(*args)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        p = run("examples/inspect_item.py")
        self.assertIn("SINGLE_FORWARD_THEN_STABLE", p.stdout)


class TestRerunGates(unittest.TestCase):
    """experiment/run_gpu.py must refuse by default and never touch the original records."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ex = Path(self.tmp.name) / "execution.json"
        self.ex.write_text(json.dumps({"gpu-smoke": {"approved": False}, "public-rerun-full": {"approved": False}}))
        self.patches = [mock.patch.object(run_gpu, "EXECUTION", self.ex)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def approve(self, **kw):
        self.ex.write_text(json.dumps({k: {"approved": v} for k, v in kw.items()}))

    def call(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_gpu.main(list(argv))
        return rc, buf.getvalue()

    def test_repository_default_is_not_approved(self):
        ex = json.loads((ROOT / "execution.json").read_text())
        self.assertFalse(ex["gpu-smoke"]["approved"])
        self.assertFalse(ex["public-rerun-full"]["approved"])

    def test_refuses_without_approval(self):
        for mode in ("smoke", "full"):
            with self.assertRaises(run_gpu.Refused) as cm:
                self.call(mode, "--out", "runs/public-t", "--download-weights", "--confirm-full", run_gpu.FULL_PHRASE,
                          "--dry-run")
            self.assertIn("approved", str(cm.exception))

    def test_refuses_without_download_flag(self):
        self.approve(**{"gpu-smoke": True})
        with self.assertRaises(run_gpu.Refused) as cm:
            self.call("smoke", "--out", "runs/public-t", "--dry-run")
        self.assertIn("download", str(cm.exception))

    def test_full_needs_exact_phrase(self):
        self.approve(**{"public-rerun-full": True})
        for phrase in ("", "yes", "n12b-v1 full rerun "):
            with self.assertRaises(run_gpu.Refused):
                self.call("full", "--out", "runs/public-t", "--download-weights", "--confirm-full", phrase, "--dry-run")

    def test_output_directory_rules(self):
        self.approve(**{"gpu-smoke": True})
        for out in ("runs/n12b/new", "runs/n12b", "runs/pilot/x", "/tmp/elsewhere", "outputs/x", "runs"):
            with self.assertRaises(run_gpu.Refused, msg=out):
                self.call("smoke", "--out", out, "--download-weights", "--dry-run")
        with tempfile.TemporaryDirectory(dir=ROOT / "runs") as existing:
            with self.assertRaises(run_gpu.Refused):
                self.call("smoke", "--out", existing, "--download-weights", "--dry-run")

    def test_dry_run_commands(self):
        self.approve(**{"gpu-smoke": True, "public-rerun-full": True})
        with mock.patch.object(run_gpu.subprocess, "run") as sp:
            rc, out = self.call("smoke", "--out", "runs/public-t1", "--download-weights", "--dry-run")
            self.assertEqual(rc, 0)
            self.assertIn("--small", out)
            self.assertNotIn("--gcs", out)
            self.assertIn("runs/public-t1/resume", out)
            rc, out = self.call("full", "--out", "runs/public-t2", "--download-weights", "--confirm-full",
                                run_gpu.FULL_PHRASE, "--dry-run")
            self.assertEqual(rc, 0)
            self.assertNotIn("--small", out)
            sp.assert_not_called()
        self.assertFalse((ROOT / "runs" / "public-t1").exists())

    def test_launch_with_mocked_runner(self):
        self.approve(**{"gpu-smoke": True})
        name = "public-test-mocked"
        try:
            with mock.patch.object(run_gpu.subprocess, "run", return_value=mock.Mock(returncode=0)) as sp, \
                    mock.patch.object(run_gpu.shutil, "which", return_value="/usr/bin/nvidia-smi"):
                rc, _ = self.call("smoke", "--out", f"runs/{name}", "--download-weights")
            self.assertEqual(rc, 0)
            cmd, = sp.call_args.args
            env = sp.call_args.kwargs["env"]
            self.assertEqual(cmd[2], str(ROOT / "n12b" / "run_n12b.py"))
            self.assertEqual(env["USE_HUB_KERNELS"], "NO")
            self.assertTrue((ROOT / "runs" / name / "LAUNCH.json").exists())
        finally:
            import shutil
            shutil.rmtree(ROOT / "runs" / name, ignore_errors=True)

    def test_no_driver_refused(self):
        self.approve(**{"gpu-smoke": True})
        with mock.patch.object(run_gpu.shutil, "which", return_value=None), \
                mock.patch.object(run_gpu.subprocess, "run") as sp:
            with self.assertRaises(run_gpu.Refused):
                self.call("smoke", "--out", "runs/public-t3", "--download-weights")
            sp.assert_not_called()
        self.assertFalse((ROOT / "runs" / "public-t3").exists())

    def test_tiny_needs_local_model(self):
        with mock.patch.object(run_gpu, "TINY", ROOT / "local" / "does-not-exist"):
            with self.assertRaises(run_gpu.Refused):
                self.call("tiny", "--out", "runs/public-t4", "--dry-run")


class TestPublicationHygiene(unittest.TestCase):
    PRIVATE = [re.compile(p) for p in (
        r"gs://(?!<RUN_BUCKET>|BUCKET\b)[a-z0-9]", r"[a-z0-9-]+@[a-z0-9-]+\.iam\.gserviceaccount\.com",
        r"/Users/[a-z]", r"/home/[a-z]+/", r"\b[\w.-]+@gmail\.com", r"\b[\w-]+\.local\b(?!/)",
        r"\bhf_[A-Za-z0-9]{20,}", r"\bsk-[A-Za-z0-9]{20,}", r"AKIA[0-9A-Z]{16}")]
    TEXT = {".py", ".md", ".json", ".jsonl", ".txt", ".csv", ".cff", ".toml", ".log", ".sh", ".bib", ""}

    def files(self):
        me = Path(__file__).resolve()
        return [p for p in tracked_files() if p.suffix in self.TEXT and p.resolve() != me and p.is_file()]

    def test_no_private_identifiers(self):
        hits = []
        for p in self.files():
            t = p.read_text(errors="replace")
            for rx in self.PRIVATE:
                m = rx.search(t)
                if m:
                    hits.append(f"{p.relative_to(ROOT)}: {m.group(0)[:40]}")
        self.assertEqual(hits, [])

    def test_no_ai_attribution_or_ledgers(self):
        bad = []
        for p in self.files():
            t = p.read_text(errors="replace")
            for s in ("Co-authored-by", "Generated with", "claude.ai/code", "noreply@anthropic.com"):
                if s in t:
                    bad.append(f"{p.relative_to(ROOT)}: {s}")
        names = [p.name for p in tracked_files()]
        for n in ("LEDGER.json", "attempts.jsonl", "cost_projection.json", "tokenizer.json", ".env"):
            if n in names:
                bad.append(n)
        self.assertFalse(any(p.suffix in (".safetensors", ".bin", ".pt", ".pdf", ".png", ".tex", ".ipynb")
                             for p in tracked_files()))
        self.assertEqual(bad, [])

    def test_gitignore(self):
        g = (ROOT / ".gitignore").read_text()
        for line in ("runs/*", "!runs/n12b/", "!runs/pilot/", "local/", ".env"):
            self.assertIn(line, g.splitlines())

    @unittest.skipUnless((ROOT / ".git").exists(), "needs the git checkout")
    def test_single_commit_author(self):
        log = subprocess.run(["git", "log", "--format=%an <%ae>|%cn <%ce>|%B"], cwd=ROOT, capture_output=True,
                             text=True)
        if log.returncode:
            self.skipTest("no commits yet")
        for entry in [e for e in log.stdout.split("\n") if "|" in e]:
            a, c, _ = entry.split("|", 2)
            self.assertEqual(a, "David M. Woollard <1724687+woollard@users.noreply.github.com>")
            self.assertEqual(c, a)


if __name__ == "__main__":
    unittest.main()
