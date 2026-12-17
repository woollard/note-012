"""Produce the published, sanitized copy of the execution log (run once by the author before publication).

  python3 -I publication/sanitize_log.py ORIGINAL_LOG runs/n12b/run-20261125T153834Z/n12-spike.sanitized.log

The original log (runs/n12b/run-20261125T153834Z/n12-spike.log, sha256 in runs/n12b/RESULTS-MANIFEST.json) names
the author's private cloud project, storage bucket and service account. Those identifiers are replaced with fixed
placeholders; nothing else changes (same lines, same order). The original is not redistributed. The identifiers
themselves are supplied at run time (--private-term) and are not written into this repository.
"""
import argparse
import hashlib
import json
import sys

PLACEHOLDERS = {"bucket": "gs://<RUN_BUCKET>", "project": "<PROJECT_ID>", "service_account": "<SERVICE_ACCOUNT>"}


def sanitize(text: str, terms: dict) -> str:
    # longest first, so a bucket that contains the project id is replaced as a whole
    for kind, value in sorted(terms.items(), key=lambda kv: -len(kv[1])):
        text = text.replace(value, PLACEHOLDERS[kind])
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--private-term", action="append", default=[], metavar="KIND=VALUE",
                    help="kind is bucket, project or service_account")
    a = ap.parse_args()
    terms = dict(t.split("=", 1) for t in a.private_term)
    raw = open(a.src, "rb").read()
    out = sanitize(raw.decode("utf-8"), terms)
    for v in terms.values():
        if v in out:
            sys.exit(f"identifier still present after sanitization")
    open(a.dst, "w", encoding="utf-8", newline="").write(out)
    print(json.dumps({"original_sha256": hashlib.sha256(raw).hexdigest(),
                      "sanitized_sha256": hashlib.sha256(out.encode()).hexdigest(),
                      "lines": out.count("\n"), "placeholders": sorted(PLACEHOLDERS.values())}))


if __name__ == "__main__":
    main()
