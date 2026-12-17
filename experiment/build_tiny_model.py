"""Build the tiny random-weight model used by the offline tests and by `experiment/run_gpu.py tiny`.

  python3 experiment/build_tiny_model.py --config-dir DIR

DIR must hold the pinned checkpoint's small files (config.json and the tokenizer files; no weights) from revision
c90921bd5f78df6c8168173b9f8a3a850320c594 of the upstream model repository named in n12b/MANIFEST-n12b-v1.json
("model.repo"). This script does not download anything. The tiny model keeps the real layer count, loop range and
attention layout and shrinks every width (spike/bench.py tiny_config_dict, unchanged); its weights are random, so
its outputs are meaningless by design. It is written to local/offline-bench/tiny (git-ignored), where the frozen
tests (tests/test_n12b_shared_forward.py, tests/test_n12b_runner_resume.py) look for it.
Needs the GPU dependency group (torch 2.9.1, transformers 5.24.0); a CPU build of torch is enough.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "local" / "offline-bench" / "tiny"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", required=True)
    a = ap.parse_args()
    cfg = Path(a.config_dir)
    man = json.loads((ROOT / "n12b" / "MANIFEST-n12b-v1.json").read_text())
    tok = cfg / "tokenizer.json"
    if not (cfg / "config.json").exists() or not tok.exists():
        sys.exit("config.json and tokenizer.json are required in --config-dir")
    if hashlib.sha256(tok.read_bytes()).hexdigest() != man["files"]["local/tokenizer/tokenizer.json"]:
        sys.exit("tokenizer.json is not the frozen one (sha256 differs)")
    if OUT.exists():
        sys.exit(f"{OUT.relative_to(ROOT)} already exists")
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    sys.path.insert(0, str(ROOT / "spike"))
    import bench  # the frozen bench module; build_tiny and tiny_config_dict are used unchanged
    import torch
    torch.manual_seed(0)
    bench.build_tiny(str(cfg), str(OUT))
    print(f"written: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
