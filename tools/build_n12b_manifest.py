"""Write n12b/MANIFEST-n12b-v1.json: the PROPOSED freeze manifest (hashes of every file that defines the
experiment, plus the pre-registered parameters). Status stays PROPOSED until the owner approves the freeze; the
freeze is then the git tag n12b-v1-manifest on the commit containing this file.

  .venv/bin/python -I tools/build_n12b_manifest.py
"""
import hashlib
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = [
    "design/NOTE12B-PROTOCOL.md", "design/REFERENCES-12b.bib",
    "src/n12/generate.py", "src/n12/render.py", "src/n12/core.py", "src/n12/oracle_check.py",
    "src/n12b/__init__.py", "src/n12b/stimuli.py", "src/n12b/selfgen.py", "src/n12b/score.py", "src/n12b/stats.py",
    "src/n12b/shared_forward.py",
    "tools/build_n12b_stimuli.py", "tools/validate_n12b_stimuli.py", "tools/analyze_n12b.py",
    "tools/simulate_n12b_outputs.py", "tools/power_n12b.py", "tools/power_n12b_size.py", "tools/costs_n12b_v1.py",
    "tools/report_shared_forward_tiny.py", "tools/build_n12b_manifest.py", "tools/write_prefix_examples.py",
    "tools/analyze_budget_design.py", "design/budget_design_analysis.json", "design/NOTE12B-PROPOSAL.md",
    "tests/test_n12b.py", "tests/test_n12b_shared_forward.py", "tests/test_n12b_analysis.py",
    "n12b/run_n12b.py", "n12b/acceptance_criteria.json", "n12b/n12b_stimuli.json", "n12b/stimuli_validation.json",
    "n12b/archived_pilot_nocot_ref.json", "n12b/offline_shared_forward_check.json", "n12b/power_simulation.json",
    "n12b/power_size_search.json", "n12b/power_final.json", "n12b/cost_projection.json", "n12b/PREFIX-EXAMPLES.md",
    "n12b/pin_verification.json", "tests/test_n12b_runner_resume.py",
    "spike/bench.py", "spike/diagnostic_stimuli.json", "spike/requirements-spike.txt", "data/namepool-v1.json", "local/tokenizer/tokenizer.json",
]


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


def main():
    S = json.load(open(os.path.join(ROOT, "n12b/n12b_stimuli.json")))
    crit = json.load(open(os.path.join(ROOT, "n12b/acceptance_criteria.json")))
    missing = [f for f in FILES if not os.path.exists(os.path.join(ROOT, f))]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    man = {
        "manifest": "n12b-v1", "status": "FROZEN at git tag n12b-v1-manifest (owner approval 2026-11-25); launch requires separate approval",
        "relation_to_note12": "new study; pilot-v1 and calib-v1 remain closed; no pooling of observations",
        "model": {"repo": "thinkingmachines/TML-d24-varloop-research", "revision": "c90921bd5f78df6c8168173b9f8a3a850320c594",
                  "main_shard_sha256": "79e60b65c4f2a2a5acdb8e3c7b6994bf00da5477f45d18027afbfad752a64595",
                  "transformers": "5.24.0", "torch": "2.9.1+cu129", "attention": "eager", "experts": "bf16 dequantized",
                  "loop_counts": [1, 2, 3, 4, 5], "excluded": "P = 6-8 (untrained)"},
        "design": {"namespace": S["namespace"], "families_full_design": S["n_families"],
                   "primary_supplement": S.get("supplement", {}), "k_levels": S["k_levels"], "window": S["window"],
                   "conditions": {"FULL": [0, 1, 2, 3], "HEADER": "r=k", "STATE": [1, 2], "WRONG": [1, 2],
                                  "IRREL": "r=k, length-matched (+-2 tokens) to FULL r=2"},
                   "effort": S["effort"], "n_items": {"main": len(S["main"]), "val": len(S["val"]), "self": len(S["self"])},
                   "stimuli_sha256": S["sha256"]},
        "primary": {"cell": "FULL, r = 2 (all families)", "outcomes": ["target", "progress"],
                    "contrasts": ["P3-P1", "P5-P3"], "multiplicity": "Holm over the 4 superiority tests, alpha 0.05",
                    "sesoi": 0.10, "equivalence": "TOST: 90% family-bootstrap CI inside (-0.10, +0.10)",
                    "inference": "family-level means of within-item contrasts; sign-flip p (10,000); family percentile bootstrap (10,000); fixed seeds",
                    "key_secondary": "privileged P=3: quadratic contrast P3-(P1+P5)/2 (Holm over 2 outcomes) > 0 and P5-P3 95% CI upper < 0"},
        "validity_gates": {"C0": crit, "analysis": {"exec_fail_max": 0.02, "mass_median_min": 0.80, "copy_min": 0.90,
                                                    "natural_end_min": 0.95}},
        "execution": {"order": "C0 -> C1 (primary cell + copy control first) -> C2; exit 3 and stop after C0 failure",
                      "counts": {"C0_forwards": 624, "C1_items": 3584, "C2_items": 723, "total_forwards": 4931,
                                 "item_P_observations": 21535, "primary_cell_items": 768},
                      "atomic_unit": "one item = one JSONL line with all five per-P rows; block of 64 items flushed, fsynced, uploaded",
                      "resume": "Spot preemption only; at most one retry; C0 rerun every session; resumed lines validated (C0-passed session, same manifest/stimuli/versions, prompt hash, complete P set); identical duplicates dropped, conflicting duplicates fatal",
                      "zones": "us-east1 / us-west1 Spot", "max_run_minutes_per_launch": 150,
                      "ceiling_usd_inclusive": 5.0, "expected_usd": 1.53, "worst_single_launch_usd": 4.13,
                      "infrastructure": "startup/provision/supervisor committed separately after the tag; bundle built by git archive from the tag; runner integrity check against this manifest"},
        "pins": {"tokenizer_sha256": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
                 "verification": "n12b/pin_verification.json"},
        "files": {f: sha(f) for f in FILES},
        "git_head_at_build": subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"]).decode().strip(),
    }
    json.dump(man, open(os.path.join(ROOT, "n12b/MANIFEST-n12b-v1.json"), "w"), indent=1, sort_keys=True)
    print(json.dumps({"files": len(man["files"]), "stimuli_sha256": S["sha256"]}))


if __name__ == "__main__":
    main()
