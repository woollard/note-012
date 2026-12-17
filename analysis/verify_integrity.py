"""Workflow F: integrity of this repository (standard library only; a few seconds).

  python3 analysis/verify_integrity.py

Checks, without recomputing any result:
  * SHA256SUMS: every file verifies;
  * every original file is byte-identical to the private freeze or results commit it came from
    (publication/PROVENANCE.json), and every redistributed file named in the frozen manifest
    (n12b/MANIFEST-n12b-v1.json) and in runs/n12b/RESULTS-MANIFEST.json matches its recorded sha256;
  * the files that are not redistributed are exactly the documented ones;
  * the stimulus file's content hash and every prompt hash recompute; every recorded line names a frozen
    item with its frozen prompt hash; the C0 records are complete.
For the full numerical reproduction run analysis/reproduce_note.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reproduce_note as R  # noqa: E402


def main():
    R.s1_provenance()
    R.s2_stimuli()
    R.s3_records()
    R.s9_sums()
    bad = [c for c in R.CHECKS if not c["ok"]]
    print(f"\n{len(R.CHECKS) - len(bad)}/{len(R.CHECKS)} integrity checks " + ("OK" if not bad else "FAILED"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
