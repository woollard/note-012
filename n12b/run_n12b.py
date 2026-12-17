"""Note 12b runner (Design C). Runs ON the GPU VM through the existing bench.py infrastructure (S0/S0b gates,
pinned download + sha256, explicit loop config, one load). Launch requires separate owner approval.
Offline-tested on the tiny model only (--local-model local/offline-bench/tiny --device cpu --small).

Integrity (before any model work):
  * every frozen file the runner uses is hashed and compared with MANIFEST-n12b-v1.json; on the VM the manifest
    status must be FROZEN; any mismatch is fatal (infrastructure cannot silently change scientific behaviour);
  * transformers == 5.24.0 (bench.s0_env) and torch 2.9.1.*; the checkpoint's tokenizer.json sha256 must equal
    the frozen local tokenizer; checkpoint revision and main-shard sha256 are pinned in bench.s1_download.

Phases, in order, every session:
  C0  shared-forward validation GATE (never resumed, rerun in every session). Shared forward vs independent full
      forwards at P = 1..5 in the same session (V1-V5 at each P switch), determinism baseline, archived reference
      (diagnostic). Criteria: acceptance_criteria.json (frozen). On ANY failure: exit 3; C1/C2 never start.
  C1  main items (primary cell + copy control first: execution_order); C2 self-generated prefixes. One shared
      forward per item.

Atomic execution boundary = ONE ITEM: its five per-P readouts are serialized as a single JSONL line
{"item_id", "prompt_sha256", "session", "rows": [5 rows]}. Lines are appended per block of 64 items, flushed,
fsynced and uploaded. A completed observation is a persisted line; nothing persisted is ever recomputed.
Resume (after a Spot preemption, owner-approved retry only): the previous session's raw files and results.json
are placed in ./resume/. A resumed line is accepted only if the previous session passed C0 and has the same
manifest, stimuli and software versions, the line parses, its item exists with the same prompt_sha256, and it
has exactly P = 1..5. Exact duplicates are dropped and counted; conflicting duplicates are fatal; partial or
unparseable lines are dropped and their items recomputed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
for p in (os.path.join(HERE, "src"), os.path.join(PARENT, "src"), HERE, os.path.join(PARENT, "spike")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)
import bench  # noqa: E402

PASSES = (1, 2, 3, 4, 5)
BLOCK = 64
EXIT_C0_FAILED = 3
MANIFEST_NAME = "MANIFEST-n12b-v1.json"
# frozen files the runner itself depends on (manifest-relative paths)
REQUIRED = ["n12b/run_n12b.py", "n12b/acceptance_criteria.json", "n12b/n12b_stimuli.json",
            "n12b/archived_pilot_nocot_ref.json", "src/n12b/__init__.py", "src/n12b/shared_forward.py",
            "spike/bench.py", "spike/diagnostic_stimuli.json", "spike/requirements-spike.txt"]


def locate(rel):
    """Manifest-relative path -> file on this machine (repo layout locally; flat + src/ bundle on the VM)."""
    for c in (os.path.join(PARENT, rel), os.path.join(HERE, rel), os.path.join(HERE, os.path.basename(rel))):
        if os.path.exists(c):
            return c
    return None


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def integrity(require_frozen: bool) -> dict:
    mp = locate(f"n12b/{MANIFEST_NAME}")
    if not mp:
        bench.fatal("manifest not found")
    man = json.load(open(mp))
    if require_frozen and not str(man.get("status", "")).startswith("FROZEN"):
        bench.fatal(f"manifest status is not FROZEN: {man.get('status')}")
    bad = {}
    for rel in REQUIRED:
        p = locate(rel)
        want = man["files"].get(rel)
        got = sha_file(p) if p else None
        if want is None or got != want:
            bad[rel] = {"want": want, "got": got, "path": p}
    # on the VM the startup script installs packages from a flat copy of requirements-spike.txt: it must be frozen too
    flat = os.path.join(PARENT, "requirements-spike.txt")
    if os.path.exists(flat) and sha_file(flat) != man["files"].get("spike/requirements-spike.txt"):
        bad["requirements-spike.txt (flat, installed)"] = {"want": man["files"].get("spike/requirements-spike.txt"),
                                                           "got": sha_file(flat), "path": flat}
    if bad:
        bench.R["integrity"] = {"ok": False, "mismatch": bad}
        bench.fatal("frozen-file hash mismatch: " + ", ".join(sorted(bad)))
    out = {"ok": True, "manifest_sha256": sha_file(mp), "status": man.get("status"), "checked": REQUIRED,
           "tokenizer_sha256_frozen": man["files"]["local/tokenizer/tokenizer.json"]}
    bench.R["integrity"] = out
    bench.save()
    return out


def versions() -> dict:
    import torch
    import transformers
    v = {"torch": torch.__version__, "transformers": transformers.__version__}
    if transformers.__version__ != "5.24.0" or not torch.__version__.startswith("2.9.1"):
        bench.fatal(f"software versions differ from the frozen environment: {v}")
    return v


def check_tokenizer(model_path, frozen_sha):
    p = os.path.join(model_path, "tokenizer.json")
    got = sha_file(p) if os.path.exists(p) else None
    bench.R["tokenizer_check"] = {"sha256": got, "frozen": frozen_sha, "ok": got == frozen_sha}
    bench.save()
    if got != frozen_sha:
        bench.fatal("checkpoint tokenizer.json differs from the frozen tokenizer")


# ----------------------------------------------------------------------------- persistence
def persist(path, lines):
    with open(path, "a") as f:
        for ln in lines:
            f.write(json.dumps(ln, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    if bench.ARGS.gcs:
        import subprocess
        subprocess.run(["gcloud", "storage", "cp", "-q", path, f"{bench.ARGS.gcs}/{os.path.basename(path)}"], check=False)


def load_resume(resume_dir, fname, items, ctx) -> tuple:
    """-> (accepted lines in file order, report). Applies every pre-registered acceptance rule."""
    rep = {"file": fname, "accepted": 0, "dropped_unparseable": 0, "dropped_invalid": 0, "duplicates_identical": 0}
    p = os.path.join(resume_dir, fname)
    prev_r = os.path.join(resume_dir, "results.json")
    if not os.path.exists(p):
        return [], dict(rep, present=False)
    if not os.path.exists(prev_r):
        bench.fatal("resume data without the previous session's results.json")
    prev = json.load(open(prev_r))
    reasons = []
    if not (prev.get("C0") or {}).get("pass"):
        reasons.append("previous session did not pass C0")
    if (prev.get("integrity") or {}).get("manifest_sha256") != ctx["manifest_sha256"]:
        reasons.append("manifest differs")
    if prev.get("stimuli_sha256") != ctx["stimuli_sha256"]:
        reasons.append("stimuli differ")
    if prev.get("versions") != ctx["versions"]:
        reasons.append("software versions differ")
    if reasons:
        bench.fatal("resume refused: " + "; ".join(reasons))
    sessions = set(prev.get("sessions_included") or []) | {prev.get("session")}
    seen, out = {}, []
    for raw in open(p):
        try:
            ln = json.loads(raw)
        except json.JSONDecodeError:
            rep["dropped_unparseable"] += 1
            continue
        it = items.get(ln.get("item_id"))
        rows = ln.get("rows") or []
        ok = (it is not None and ln.get("prompt_sha256") == it["prompt_sha256"] and ln.get("session") in sessions
              and sorted(r.get("P") for r in rows) == list(PASSES)
              and all(r.get("item_id") == ln["item_id"] for r in rows))
        if not ok:
            rep["dropped_invalid"] += 1
            continue
        key = ln["item_id"]
        if key in seen:
            if json.dumps(seen[key], sort_keys=True) != json.dumps(ln, sort_keys=True):
                bench.fatal(f"conflicting duplicate record for {key}")
            rep["duplicates_identical"] += 1
            continue
        seen[key] = ln
        out.append(ln)
    rep["accepted"] = len(out)
    rep["present"] = True
    rep["from_sessions"] = sorted(s for s in sessions if s)
    return out, rep


# ----------------------------------------------------------------------------- measurement
def set_P_verified(model, tok, stim, P):
    from n12b import shared_forward as sf
    sf.set_passes(model, P)
    v = bench.verify(model, tok, stim, P)
    bench.R.setdefault("verify_log", []).append({"P": P, "t": time.time(), "all_ok": v["all_ok"],
                                                  "V2": v["V2_layer_visits"]["total"], "V4": v["V4_cache_layers"]["observed"],
                                                  "V5": v["V5_hidden_states"]["observed"], "fp": v["V6_fingerprint"]})
    bench.save()
    return v["all_ok"]


def candidate_record(logits_last, cand):
    import torch
    lp = torch.log_softmax(logits_last.double(), -1)
    ids = torch.tensor(list(cand.values()), device=lp.device)
    first = dict(zip(cand.keys(), lp[ids].tolist()))
    return first, int(lp.argmax()), lp


def shared_rows(model, tok, item, capture=True):
    import torch
    from n12b import shared_forward as sf
    ids = bench.encode(tok, item["prompt"])
    visits = []
    out = sf.shared_forward(model, ids, max_p=5, capture=capture, counter=visits)
    struct_ok = len(visits) == 96 and sorted(out["logits"]) == list(PASSES)
    rows, prev_lp = [], None
    for p in PASSES:
        first, vocab_argmax, lp = candidate_record(out["logits"][p][0, -1], item["candidate_first_ids"])
        diag = {}
        if prev_lp is not None:
            diag["kl_prev_exit_fullvocab"] = float(torch.sum(lp.exp() * (lp - prev_lp)).item())
        if capture and p > 1:
            a, b = out["core_last"][p - 1][0], out["core_last"][p][0]
            diag["core_cos_prev"] = float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())
            diag["core_delta_norm"] = float((b - a).norm().item())
            diag["core_norm"] = float(b.norm().item())
        prev_lp = lp
        rows.append({"item_id": item["item_id"], "P": p, "first_logprobs": first, "vocab_argmax": vocab_argmax,
                     "structural_ok": struct_ok, "n_tokens": int(ids.shape[1]), **diag})
    return rows, out


def phase_c0(model, tok, stim, outdir, small):
    """True only if every pre-registered acceptance criterion holds (this session)."""
    import math
    from n12b import shared_forward as sf
    crit = json.load(open(locate("n12b/acceptance_criteria.json")))
    items = stim["val"][:6] if small else stim["val"]
    shared = {}
    for it in items:
        _, out = shared_rows(model, tok, it, capture=False)
        shared[it["item_id"]] = {p: out["logits"][p].detach().to("cpu") for p in PASSES}
    comps, ok = [], True
    for P in PASSES:
        if not set_P_verified(model, tok, stim, P):
            bench.R["errors"].append({"phase": "C0", "P": P, "error": "structural verification failed"})
            ok = False
            continue
        n_det = 0
        for it in items:
            d = sf.direct_forward(model, bench.encode(tok, it["prompt"]), P).to("cpu")
            c = sf.compare(shared[it["item_id"]][P], d, list(it["candidate_first_ids"].values()))
            row_ok = (c["max_abs_logit"] <= crit["max_abs_logit"] and c["max_abs_norm_logprob"] <= crit["max_abs_norm_logprob"]
                      and c["tv"] <= crit["max_tv"] and (c["argmax_equal"] or c["direct_margin"] < crit["argmax_margin_min"]))
            ok &= row_ok
            comps.append({"item_id": it["item_id"], "P": P, "kind": "shared_vs_direct", "ok": row_ok, **c})
            if P in (3, 5) and n_det < (2 if small else 24):
                n_det += 1
                d2 = sf.direct_forward(model, bench.encode(tok, it["prompt"]), P).to("cpu")
                c2 = sf.compare(d2, d, list(it["candidate_first_ids"].values()))
                det_ok = (c2["max_abs_logit"] <= crit["max_abs_logit"] and c2["max_abs_norm_logprob"] <= crit["max_abs_norm_logprob"]
                          and c2["tv"] <= crit["max_tv"])
                ok &= det_ok
                comps.append({"item_id": it["item_id"], "P": P, "kind": "direct_vs_direct", "ok": det_ok, **c2})
    diag = []
    for r in (stim["archived_pilot_nocot"][:5] if small else stim["archived_pilot_nocot"]):
        out = sf.shared_forward(model, bench.encode(tok, r["prompt"]), max_p=5)
        for p in PASSES:
            first, _, _ = candidate_record(out["logits"][p][0, -1], r["candidate_first_ids"])
            a = r["archived_first_logprobs"].get(str(p))
            if a:
                za, zb = math.log(sum(math.exp(x) for x in first.values())), math.log(sum(math.exp(x) for x in a.values()))
                la = {n: v - za for n, v in first.items()}
                lb = {n: v - zb for n, v in a.items()}
                diag.append({"item_id": r["item_id"], "P": p, "argmax_equal": max(la, key=la.get) == max(lb, key=lb.get),
                             "max_abs_norm_logprob": max(abs(la[n] - lb[n]) for n in la)})
    sess = bench.R["session"]
    for fn, rows in (("raw_c0.jsonl", comps), ("raw_c0_archived_diag.jsonl", diag)):
        persist(os.path.join(outdir, fn.replace(".jsonl", f".{sess}.jsonl")), [dict(r, session=sess) for r in rows])
    bench.R["C0"] = {"pass": bool(ok), "n_comparisons": len(comps), "n_failed": sum(not c["ok"] for c in comps),
                     "max_abs_logit": max((c["max_abs_logit"] for c in comps), default=None),
                     "archived_argmax_agree": (sum(d["argmax_equal"] for d in diag) / len(diag)) if diag else None}
    bench.save()
    return ok


def phase_scan(model, tok, items, outdir, fname, tag, resume_dir, ctx):
    path = os.path.join(outdir, fname)
    by_id = {it["item_id"]: it for it in items}
    if os.path.exists(path):
        bench.fatal(f"{fname} already exists in the output directory (refusing to append to an unknown file)")
    accepted, rep = load_resume(resume_dir, fname, by_id, ctx) if resume_dir else ([], {"present": False})
    if accepted:
        persist(path, accepted)
    done = {ln["item_id"] for ln in accepted}
    bench.R.setdefault("resume", {})[tag] = rep
    todo = [it for it in items if it["item_id"] not in done]
    bench.R.setdefault("execution", {})[tag] = {"items_total": len(items), "resumed": len(done), "to_run": len(todo)}
    bench.save()
    sess = bench.R["session"]
    for b0 in range(0, len(todo), BLOCK):
        if not bench.guard(f"{tag}-block{b0 // BLOCK}", 120):
            return False
        lines, t0 = [], time.time()
        for it in todo[b0:b0 + BLOCK]:
            try:
                rows = shared_rows(model, tok, it)[0]
            except Exception as e:
                rows = [{"item_id": it["item_id"], "P": p, "exec_error": repr(e)[:500]} for p in PASSES]
            lines.append({"item_id": it["item_id"], "prompt_sha256": it["prompt_sha256"], "session": sess, "rows": rows})
        persist(path, lines)
        bench.R.setdefault(tag, []).append({"block": b0 // BLOCK, "items": len(lines), "s": time.time() - t0})
        bench.save()
    return True


def execution_order(items):
    """Pre-registered order: the primary cell and the copy control (FULL r = 2 and r = 0, all 384 families) first,
    then the rest in stimulus-file order, so an interruption costs secondary data before primary data."""
    first = [it for it in items if it["condition"] == "FULL" and it["r"] in (0, 2)]
    rest = [it for it in items if not (it["condition"] == "FULL" and it["r"] in (0, 2))]
    return first + rest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gcs", default="")
    ap.add_argument("--deadline-epoch", type=float, required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--local-model", default="", help="offline validation only (also permits a PROPOSED manifest)")
    ap.add_argument("--resume-dir", default=os.path.join(HERE, "resume"))
    ap.add_argument("--small", action="store_true", help="offline validation: a few items per phase")
    args = ap.parse_args()
    bench.ARGS = args
    bench.R["schema"] = "n12b-results-v1"
    bench.R["session"] = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    outdir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(outdir, exist_ok=True)
    ig = integrity(require_frozen=not args.local_model)
    stim = json.load(open(locate("n12b/n12b_stimuli.json")))
    stim["canary"] = json.load(open(locate("spike/diagnostic_stimuli.json")))["canary"]
    stim["archived_pilot_nocot"] = json.load(open(locate("n12b/archived_pilot_nocot_ref.json")))
    bench.R["stimuli_sha256"] = stim.get("sha256")
    bench.s0_env()
    bench.R["versions"] = versions()
    resume_dir = args.resume_dir if os.path.isdir(args.resume_dir) else None
    if resume_dir:
        prev = os.path.join(resume_dir, "results.json")
        if os.path.exists(prev):
            p = json.load(open(prev))
            bench.R["sessions_included"] = sorted(set(p.get("sessions_included") or []) | {p.get("session")})
    if args.local_model:
        path = args.local_model
    else:
        try:
            bench.s0b_gate()
        except SystemExit:
            raise
        except Exception as e:
            bench.fatal(f"S0b gate exception: {e!r}"[:3000])
        path = bench.s1_download()
    check_tokenizer(path, ig["tokenizer_sha256_frozen"])
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model, cls, load_s = bench.load(path, 5)
    bench.R["load"] = {"class": cls, "load_s": load_s}
    bench.save()
    ctx = {"manifest_sha256": ig["manifest_sha256"], "stimuli_sha256": stim.get("sha256"), "versions": bench.R["versions"]}
    try:
        if not phase_c0(model, tok, stim, outdir, args.small):
            bench.R["stopped"] = "C0 acceptance failed: C1/C2 not run (pre-registered stop)"
            bench.R["finished"] = time.time()
            bench.save()
            sys.exit(EXIT_C0_FAILED)
        main_items = stim["main"][:10] if args.small else execution_order(stim["main"])
        self_items = stim["self"][:5] if args.small else stim["self"]
        if phase_scan(model, tok, main_items, outdir, "raw_c1.jsonl", "C1", resume_dir, ctx):
            phase_scan(model, tok, self_items, outdir, "raw_c2.jsonl", "C2", resume_dir, ctx)
    except SystemExit:
        raise
    except Exception as e:
        import traceback
        bench.R["errors"].append({"error": repr(e)[:2000], "traceback": traceback.format_exc()[-3000:]})
        bench.save()
        bench.fatal("n12b phase exception")
    bench.R["finished"] = time.time()
    bench.R["wall_s"] = bench.R["finished"] - bench.R["started"]
    bench.save()


if __name__ == "__main__":
    main()
