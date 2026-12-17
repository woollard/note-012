"""Workflow C: regenerate the frozen stimuli from the frozen generator and compare with n12b/n12b_stimuli.json.

  python3 analysis/regenerate_stimuli.py                         # no tokenizer needed (see below)
  python3 analysis/regenerate_stimuli.py --tokenizer PATH/tokenizer.json   # complete, byte-identical rebuild

Without a tokenizer (standard library only). The frozen builder (tools/build_n12b_stimuli.py) is imported
unchanged, with a stand-in for the `tokenizers` package that refuses to count tokens. Every pointer-chasing family,
every chain, decoy, oracle window, candidate list and every rendered prompt is regenerated and compared field by
field with the frozen file. Two things depend on token counts and are therefore not rebuilt here: the IRREL
filler text (length-matched to FULL r=2 within +-2 tokens, so its prompt and prompt hash are compared only after
a tokenizer is supplied) and the stored n_tokens fields. The model-generated prefixes (arm C2) are re-cut from
the archived pilot-v1 traces (runs/pilot/pilot-v1-run1/raw_cot.jsonl) with the frozen cut rules.

With --tokenizer. The tokenizer.json of the pinned checkpoint revision (see n12b/pin_verification.json) is not
redistributed here. If you supply it, its sha256 must equal the frozen value; the frozen builder then runs
unmodified in a temporary copy of the repository, and its output must equal n12b/n12b_stimuli.json byte for byte.
The frozen independent validator (tools/validate_n12b_stimuli.py) is run on the result, and both files are written
to a new runs/public-stimuli-* directory. Nothing in n12b/ is ever written.
"""
import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFEST, ROOT, STIMULI, new_output_dir, sha  # noqa: E402

NO_TOKEN_FIELDS = {"n_tokens"}


class _NoTokenizer:
    @staticmethod
    def from_file(path):
        return _NoTokenizer()

    def encode(self, *a, **k):
        raise RuntimeError("token counting needs the pinned tokenizer (--tokenizer)")


def load_builder_without_tokenizer():
    stub = types.ModuleType("tokenizers")
    stub.Tokenizer = _NoTokenizer
    sys.modules["tokenizers"] = stub
    spec = importlib.util.spec_from_file_location("build_n12b_stimuli", ROOT / "tools" / "build_n12b_stimuli.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rebuild_without_tokenizer(families=128, supplement=256):
    """Mirror of build_n12b_stimuli.main() with token-dependent parts stubbed. Returns (main, val, self)."""
    B = load_builder_without_tokenizer()
    st = B.stimuli
    real_irrel = st.irrelevant_thinking

    def irrel_without_tokens(chain, k, target_tokens, ntok, rng):
        # The frozen irrelevant_thinking draws exactly one shuffle of FILLER from the family's prefix RNG, which the
        # next k level's decoy choice then continues from. Make the same draw; everything after it is deterministic
        # given token counts and is not rebuilt here.
        rng.shuffle(list(st.FILLER))
        return "<IRREL: needs tokenizer>"

    st.irrelevant_thinking = irrel_without_tokens
    zero = lambda s: 0  # noqa: E731
    try:
        main = []
        for f in st.make_families(st.NAMESPACE, families, B.POOL):
            main += st.build_family_items(f, zero, B.FIRST)
        fams = st.make_families(st.NAMESPACE, families + supplement, B.POOL)
        for f in fams[families:]:
            for it in st.build_family_items(f, zero, B.FIRST):
                if it["condition"] == "FULL" and it["r"] in (0, 2):
                    it["supplement"] = True
                    main.append(it)
        val = []
        for f in st.make_families(st.VAL_NAMESPACE, B.VAL_FAMILIES, B.POOL):
            its = {(i["k"], i["condition"], i["r"]): i for i in st.build_family_items(f, zero, B.FIRST)}
            val += [its[key] for key in B.VAL_PICK]
        selfs = B.self_items()
        longest = sorted((s for s in selfs if s["cut"] == "natural_end"), key=lambda s: -len(s["prompt"]))[:12]
        val += [dict(s) for s in longest]
    finally:
        st.irrelevant_thinking = real_irrel
    return main, val, selfs


def compare(new, old, label):
    """-> (n_compared, n_irrel_partial, mismatches)."""
    bad, irrel = [], 0
    if [i["item_id"] for i in new] != [i["item_id"] for i in old]:
        return len(old), 0, [f"{label}: item order or ids differ"]
    for a, b in zip(new, old):
        skip = set(NO_TOKEN_FIELDS)
        if b["condition"] == "IRREL":
            irrel += 1
            skip |= {"thinking", "prompt", "prompt_sha256"}
        ka, kb = set(a) - skip, set(b) - skip
        if ka != kb or any(a[k] != b[k] for k in kb):
            bad.append(b["item_id"])
    return len(old), irrel, bad


def without_tokenizer():
    frozen = json.loads(STIMULI.read_text())
    main, val, selfs = rebuild_without_tokenizer(frozen["n_families"], frozen["supplement"]["families"])
    ok = True
    for label, new, old in (("main (C1)", main, frozen["main"]), ("val (C0)", val, frozen["val"]),
                            ("self (C2)", selfs, frozen["self"])):
        n, irr, bad = compare(new, old, label)
        ok &= not bad
        extra = f"; {irr} IRREL items: all fields except filler text, prompt and its hash" if irr else ""
        print(f"  [{'ok' if not bad else 'MISMATCH'}] {label}: {n - len(bad)}/{n} items regenerated identically{extra}"
              + (f"  first mismatches {bad[:3]}" if bad else ""))
    print("token-dependent parts (IRREL filler, n_tokens) need --tokenizer for a byte-identical rebuild")
    return ok


def with_tokenizer(tok_path):
    man = json.loads(MANIFEST.read_text())
    want = man["files"]["local/tokenizer/tokenizer.json"]
    try:
        import tokenizers  # noqa: F401
    except ImportError:
        sys.exit("--tokenizer needs the tokenizers package: pip install '.[stimuli]'")
    got = sha(tok_path)
    if got != want:
        sys.exit(f"tokenizer sha256 {got} differs from the frozen {want}: refusing")
    out = new_output_dir("stimuli")
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for rel in ("src", "tools", "data", "pilot", "runs/pilot", "n12b/n12b_stimuli.json"):
            src = ROOT / rel
            dst = t / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)
        (t / "n12b" / "n12b_stimuli.json").unlink()      # the builder must produce it from scratch
        (t / "local" / "tokenizer").mkdir(parents=True)
        shutil.copy2(tok_path, t / "local" / "tokenizer" / "tokenizer.json")
        p = subprocess.run([sys.executable, "-I", str(t / "tools" / "build_n12b_stimuli.py")], cwd=t,
                           capture_output=True, text=True)
        if p.returncode:
            sys.exit(f"frozen builder failed:\n{p.stderr[-2000:]}")
        print("frozen builder:", p.stdout.strip())
        built = (t / "n12b" / "n12b_stimuli.json").read_bytes()
        v = subprocess.run([sys.executable, "-I", str(t / "tools" / "validate_n12b_stimuli.py")], cwd=t,
                           capture_output=True, text=True)
        shutil.copy2(t / "n12b" / "n12b_stimuli.json", out / "n12b_stimuli.json")
    (out / "stimuli_validation.json").write_text(v.stdout)
    same = built == STIMULI.read_bytes()
    print(f"  [{'ok' if same else 'MISMATCH'}] rebuilt n12b_stimuli.json is byte-identical to the frozen file "
          f"(sha256 {hashlib.sha256(built).hexdigest()[:12]})")
    vsame = v.stdout.encode() == (ROOT / "n12b" / "stimuli_validation.json").read_bytes()
    print(f"  [{'ok' if v.returncode == 0 else 'MISMATCH'}] frozen independent validator passes"
          f" (report {'identical to' if vsame else 'differs from'} n12b/stimuli_validation.json)")
    print(f"written: {out.relative_to(ROOT)}")
    return same and v.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", help="tokenizer.json of the pinned checkpoint revision (sha256-checked)")
    a = ap.parse_args()
    ok = with_tokenizer(Path(a.tokenizer)) if a.tokenizer else without_tokenizer()
    print("REGENERATION MATCH" if ok else "REGENERATION MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
