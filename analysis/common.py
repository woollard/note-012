"""Shared helpers for the Note 12 public-artifact scripts (standard library only).

Everything here reads the frozen records and calls the original frozen code (src/n12, src/n12b, tools/) unchanged.
Nothing writes into n12b/, src/, tools/ or runs/n12b/: new outputs go under runs/public-*/ (git-ignored).
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "src",):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

RUN = ROOT / "runs" / "n12b" / "run-20261125T153834Z"
EXPLORATORY = ROOT / "runs" / "n12b" / "exploratory"
STIMULI = ROOT / "n12b" / "n12b_stimuli.json"
MANIFEST = ROOT / "n12b" / "MANIFEST-n12b-v1.json"
C0_FILE = RUN / "raw_c0.20261125T154034Z-b778d420.jsonl"
C0_DIAG_FILE = RUN / "raw_c0_archived_diag.20261125T154034Z-b778d420.jsonl"
PS = (1, 2, 3, 4, 5)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha(path):
    return sha_bytes(Path(path).read_bytes())


def jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


_STIM = {}


def stimuli():
    if "s" not in _STIM:
        _STIM["s"] = json.loads(STIMULI.read_text())
    return _STIM["s"]


def items():
    s = stimuli()
    return {it["item_id"]: it for it in s["main"] + s["self"] + s["val"]}


def raw_lines(arm):
    """arm 'c1' (controlled prefixes) or 'c2' (model-generated prefixes): atomic item lines."""
    return jsonl(RUN / f"raw_{arm}.jsonl")


def rows_by_item(arm):
    return {ln["item_id"]: {r["P"]: r for r in ln["rows"]} for ln in raw_lines(arm)}


def run_tool(rel, *args):
    """Run an original frozen tool with the isolated interpreter (as documented in RESULTS-MANIFEST.json);
    return its stdout bytes."""
    p = subprocess.run([sys.executable, "-I", str(ROOT / rel), *map(str, args)], cwd=ROOT,
                       capture_output=True, check=True)
    return p.stdout


def new_output_dir(kind):
    d = ROOT / "runs" / f"public-{kind}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def pct(x, nd=1):
    """Percent at the note's precision. Python format() rounding, as in the frozen reports."""
    return format(100 * x, f".{nd}f")


def chain_offset(item, name):
    """Chain offset a of a candidate relative to the supplied state (None = outside the oracle window)."""
    win, j = item["oracle"]["chain_window"], item["oracle"]["progress_origin_index"]
    return win.index(name) - j if name in win else None


def selected(item, first_logprobs):
    """The selected answer exactly as the frozen scorer defines it (src/n12b/score.py)."""
    from n12b import score
    return score.score_row(item, first_logprobs)
