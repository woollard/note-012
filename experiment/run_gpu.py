"""Workflows G and H: run the frozen Note 12 runner (n12b/run_n12b.py) again, on your own hardware.

Nothing here was executed while preparing this repository, and nothing runs unless you approve it explicitly.

  python3 experiment/run_gpu.py tiny  --out runs/public-tiny-1                  # CPU, tiny random-weight model
  python3 experiment/run_gpu.py smoke --out runs/public-smoke-1 --dry-run       # print the plan, run nothing
  python3 experiment/run_gpu.py smoke --out runs/public-smoke-1 --download-weights
  python3 experiment/run_gpu.py full  --out runs/public-rerun-1 --download-weights --confirm-full "n12b-v1 full rerun"

Modes
  tiny   Offline validation of the runner and the shared forward on a tiny random-weight model with the real
         layer layout (CPU; minutes). Needs local/offline-bench/tiny (see docs/gpu.md, "Tiny model"). No weights
         are downloaded; scientific results are meaningless by design.
  smoke  Workflow G. The frozen runner's --small configuration on a CUDA GPU with the real checkpoint: C0 on 6
         validation items (shared forward vs independent forwards, determinism at P = 3, 5), then 10 C1 and 5 C2
         items. Downloads the pinned checkpoint (about 19.5 GB). Needs execution.json "gpu-smoke".approved = true.
  full   Workflow H. The complete frozen protocol: C0 (84 items), 3,584 C1 items and 723 C2 items (4,931 shared
         forwards; the original run took about 47 minutes on one RTX PRO 6000, including the download). Needs
         execution.json "public-rerun-full".approved = true AND --confirm-full "n12b-v1 full rerun".

Every mode writes into a NEW directory under runs/ (never into runs/n12b/, which holds the original records),
never uploads anything (the runner's --gcs option is never passed), starts without resume data (an empty
--resume-dir inside the new directory), and refuses if the output directory already exists. The frozen runner
itself re-verifies the frozen files against n12b/MANIFEST-n12b-v1.json, the software versions (torch 2.9.1,
transformers 5.24.0), the checkpoint revision, the shard sha256 and the tokenizer sha256, and stops with exit code
3 if the shared-forward validation gate C0 fails. Analyse a complete run with
  python3 -I tools/analyze_n12b.py <out-dir> > <out-dir>/ANALYSIS.json
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXECUTION = ROOT / "execution.json"
RUNNER = ROOT / "n12b" / "run_n12b.py"
TINY = ROOT / "local" / "offline-bench" / "tiny"
FULL_PHRASE = "n12b-v1 full rerun"
APPROVAL_KEY = {"smoke": "gpu-smoke", "full": "public-rerun-full"}


class Refused(SystemExit):
    pass


def refuse(msg):
    raise Refused(f"refused: {msg}")


def approved(mode):
    key = APPROVAL_KEY.get(mode)
    if key is None:
        return True
    try:
        ex = json.loads(EXECUTION.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return ex.get(key, {}).get("approved") is True


def check_out_dir(out):
    out = (ROOT / out).resolve() if not Path(out).is_absolute() else Path(out).resolve()
    runs = (ROOT / "runs").resolve()
    if runs not in out.parents:
        refuse(f"the output directory must be inside {runs}")
    if (runs / "n12b") == out or (runs / "n12b") in out.parents or (runs / "pilot") in out.parents or out == runs / "pilot":
        refuse("runs/n12b/ and runs/pilot/ hold the original records and are never written")
    if out.exists():
        refuse(f"{out} already exists; use a new directory (resuming is deliberately not automatic)")
    return out


def plan(a):
    """Validate everything that can be validated without side effects; return the runner command and env."""
    if a.mode == "tiny" and not TINY.is_dir():
        refuse(f"{TINY.relative_to(ROOT)} not found (see docs/gpu.md, 'Tiny model')")
    if a.mode in ("smoke", "full"):
        if not approved(a.mode):
            refuse(f'execution.json "{APPROVAL_KEY[a.mode]}".approved is not true')
        if not a.download_weights:
            refuse("this mode downloads the pinned checkpoint (about 19.5 GB): pass --download-weights")
    if a.mode == "full" and a.confirm_full != FULL_PHRASE:
        refuse(f'the full protocol needs --confirm-full "{FULL_PHRASE}"')
    out = check_out_dir(a.out)
    deadline = time.time() + 60 * a.deadline_minutes
    cmd = [sys.executable, "-I", str(RUNNER), "--out", str(out / "results.json"), "--deadline-epoch", f"{deadline:.0f}",
           "--resume-dir", str(out / "resume")]
    if a.mode == "tiny":
        cmd += ["--device", "cpu", "--local-model", str(TINY), "--small"]
    elif a.mode == "smoke":
        cmd += ["--device", "cuda", "--small"]
    else:
        cmd += ["--device", "cuda"]
    env = dict(os.environ, USE_HUB_KERNELS="NO")
    return out, cmd, env


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["tiny", "smoke", "full"])
    ap.add_argument("--out", required=True, help="new directory under runs/")
    ap.add_argument("--deadline-minutes", type=float, default=150.0,
                    help="the runner stops cleanly before this many minutes (the original cap was 150)")
    ap.add_argument("--download-weights", action="store_true", help="allow the 19.5 GB checkpoint download")
    ap.add_argument("--confirm-full", default="", help=f'must be exactly "{FULL_PHRASE}" for the full protocol')
    ap.add_argument("--dry-run", action="store_true", help="check everything and print the command; run nothing")
    a = ap.parse_args(argv)
    out, cmd, env = plan(a)
    print("runner command:\n  " + " ".join(cmd))
    if a.dry_run:
        print("dry run: nothing executed")
        return 0
    if shutil.which("nvidia-smi") is None and a.mode != "tiny":
        refuse("no NVIDIA driver found (nvidia-smi)")
    out.mkdir(parents=True)
    (out / "LAUNCH.json").write_text(json.dumps({"mode": a.mode, "command": cmd, "started_utc": time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "note": "public rerun; not the original n12b-v1 execution"}, indent=1))
    p = subprocess.run(cmd, cwd=ROOT, env=env)
    print(f"runner exit code {p.returncode}" + (" (C0 validation gate failed: C1/C2 not run)" if p.returncode == 3 else ""))
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
