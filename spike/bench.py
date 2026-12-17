"""Note 12 engineering feasibility spike (ENGINEERING benchmark only; diagnostic stimuli; no science).

On the GPU VM (invoked by startup.sh):
  python bench.py --out /var/n12/results.json --gcs gs://BUCKET/run --deadline-epoch EPOCH
Offline validation on a laptop CPU with a tiny random-weight model (tests/run_bench_offline.sh):
  python bench.py --out /tmp/r.json --deadline-epoch EPOCH --device cpu --local-model DIR --passes 1,3,5 --small

Stages (results.json is persisted after EVERY sub-stage; exit code != 0 on unrecoverable failure):
  S0   environment: versions, device, GPU arch support
  S0b  GATE before the 20 GB download: fetch config + tokenizer only, build a tiny random model with the
       real architecture config (24 layers, loop 6-18), run V1-V6 at P=1 and P=3 on the target device
  S1   checkpoint download (pinned revision; mtp.safetensors excluded) + sha256 of the main shard
  S2   per P in (1,3,5): fresh load -> memory -> V1-V6 -> prefill & decode throughput (batch 1/4/8)
       -> no-CoT scoring forward -> representative CoT generations (short k=4, long k=12)
  S3   in-place reconfiguration 5 -> 3 vs fresh P=3 fingerprint
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback

# Match the offline-validated environment: no Hub-fetched kernels (attempt 3, 2026-11-24: the tiny-model build failed
# only on the GPU VM, where `kernels` + CUDA make transformers try Hub kernels for the causal convolutions).
os.environ.setdefault("USE_HUB_KERNELS", "NO")

REPO = "thinkingmachines/TML-d24-varloop-research"
REVISION = "c90921bd5f78df6c8168173b9f8a3a850320c594"
SHARD = "model-00001-of-00001.safetensors"
SHARD_SHA256 = "79e60b65c4f2a2a5acdb8e3c7b6994bf00da5477f45d18027afbfad752a64595"
LOOP_START, LOOP_END, N_LAYERS = 6, 18, 24
EXPECTED_TRANSFORMERS = "5.24.0"

R: dict = {"schema": "n12-spike-results-v2", "started": time.time(), "stages": {}, "per_P": {}, "errors": []}
ARGS = None


# ----------------------------------------------------------------------------- persistence / guards
def save():
    R["updated"] = time.time()
    tmp = ARGS.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(R, f, indent=1, sort_keys=True, default=str)
    os.replace(tmp, ARGS.out)
    if ARGS.gcs:
        subprocess.run(["gcloud", "storage", "cp", "-q", ARGS.out, f"{ARGS.gcs}/results.json"], check=False)


def time_left():
    return ARGS.deadline_epoch - time.time()


def guard(stage, need_s):
    if time_left() < need_s:
        R["stages"][stage] = {"skipped": f"time guard: {time_left():.0f}s left < {need_s}s needed"}
        save()
        return False
    return True


def fatal(msg):
    R["fatal"] = msg
    R["traceback"] = traceback.format_exc()[-4000:]
    R["finished"] = time.time()
    save()
    print("FATAL:", msg, file=sys.stderr)
    sys.exit(2)


# ----------------------------------------------------------------------------- device helpers
def cuda():
    return ARGS.device == "cuda"


def sync():
    import torch
    if cuda():
        torch.cuda.synchronize()


def mem_alloc_gb():
    import torch
    return torch.cuda.memory_allocated() / 1e9 if cuda() else None


def mem_peak_gb():
    import torch
    return torch.cuda.max_memory_allocated() / 1e9 if cuda() else None


def mem_reset():
    import torch
    if cuda():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def dtype():
    import torch
    return torch.bfloat16 if cuda() else torch.float32


def oom_types():
    import torch
    return (torch.cuda.OutOfMemoryError,) if cuda() else (MemoryError,)


# ----------------------------------------------------------------------------- S0
def s0_env():
    import torch
    import transformers
    info = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "transformers": transformers.__version__, "device": ARGS.device}
    if cuda():
        if not torch.cuda.is_available():
            fatal("CUDA not available")
        cap = torch.cuda.get_device_capability(0)
        archs = torch.cuda.get_arch_list()
        info.update({"cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                     "gpu_total_mem_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
                     "capability": cap, "torch_arch_list": archs,
                     "nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                                   "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()})
        sm = f"sm_{cap[0]}{cap[1]}"
        info["arch_supported"] = sm in archs or any(a.startswith("compute_") for a in archs)
        # bf16 matmul smoke test on the device
        a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        info["bf16_matmul_ok"] = bool(torch.isfinite((a @ a).float()).all().item())
    R["stages"]["S0"] = info
    save()
    if transformers.__version__ != EXPECTED_TRANSFORMERS:
        fatal(f"transformers {transformers.__version__} != {EXPECTED_TRANSFORMERS}")
    if cuda() and not (info["arch_supported"] and info["bf16_matmul_ok"]):
        fatal("GPU arch unsupported by this torch build or bf16 matmul failed")


# ----------------------------------------------------------------------------- tiny model (S0b and offline)
def tiny_config_dict(real: dict) -> dict:
    """Shrink widths/experts but KEEP layer count, loop range and attention layout, so V1-V5 counts are real."""
    c = copy.deepcopy(real)
    c.pop("quantization_config", None)
    t = c["text_config"]
    t.update({"hidden_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
              "swa_head_dim": 32, "swa_num_attention_heads": 2, "swa_num_key_value_heads": 1,
              "n_routed_experts": 4, "num_experts_per_tok": 2, "intermediate_size": 32, "d_rel": 4})
    t["loop_config"] = dict(t["loop_config"], gate_rank=8)
    v = c.get("vision_config", {})
    v.update({"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "text_hidden_size": 64,
              "projection_hidden_dim": 32})
    m = c.get("mtp_config")
    if isinstance(m, dict):
        m.update({"hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
                  "head_dim": 32, "intermediate_size": 32})
    return c


def build_tiny(model_dir_with_config: str, out_dir: str):
    """Write a tiny random-weight checkpoint (+ tokenizer files) to out_dir; return out_dir."""
    import shutil
    import transformers
    real = json.load(open(os.path.join(model_dir_with_config, "config.json")))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(tiny_config_dict(real), f)
    cfg = transformers.AutoConfig.from_pretrained(out_dir)
    model, errs = None, []
    for cls in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM"):
        C = getattr(transformers, cls, None)
        if C is None:
            continue
        try:
            model = C.from_config(cfg)
            break
        except Exception:
            errs.append(f"{cls}: {traceback.format_exc()[-1500:]}")
    if model is None:
        raise RuntimeError("could not build tiny model from config:\n" + "\n".join(errs))
    model.save_pretrained(out_dir)
    for fn in os.listdir(model_dir_with_config):
        if fn.startswith("tokenizer") or fn in ("special_tokens_map.json", "chat_template.jinja", "generation_config.json",
                                                "processor_config.json"):
            shutil.copy(os.path.join(model_dir_with_config, fn), out_dir)
    if os.path.isdir(os.path.join(model_dir_with_config, "tiktoken")):
        shutil.copytree(os.path.join(model_dir_with_config, "tiktoken"), os.path.join(out_dir, "tiktoken"), dirs_exist_ok=True)
    return out_dir


def s0b_gate():
    """Before the big download: verify model code, hooks and loop structure on the target device."""
    from huggingface_hub import snapshot_download
    t = time.time()
    small = snapshot_download(REPO, revision=REVISION,
                              allow_patterns=["*.json", "*.jinja", "tiktoken/*"], ignore_patterns=["*.safetensors*"])
    rec = {"config_download_s": time.time() - t}
    tiny = build_tiny(small, os.path.join(os.path.dirname(ARGS.out), "tiny-model"))
    tok, stim = tok_and_prompts(small)
    for P in (1, 3):
        model, cls, load_s = load(tiny, P)
        v = verify(model, tok, stim, P)
        rec[f"P{P}"] = {"class": cls, "load_s": load_s, "verify_all_ok": v["all_ok"],
                        "V2": v["V2_layer_visits"]["ok"], "V3": v["V3_message_path"]["ok"],
                        "V4": v["V4_cache_layers"]["ok"], "V5": v["V5_hidden_states"]["ok"], "V6_repeatable": v["V6_repeatable"]}
        g = cot_generation(model, tok, stim, 0, 8)   # generate path exercised (random weights; content meaningless)
        rec[f"P{P}"]["generate_ok"] = g["generated_tokens"] > 0
        del model
        gc.collect()
        mem_reset()
    rec["ok"] = all(rec[f"P{P}"]["verify_all_ok"] and rec[f"P{P}"]["generate_ok"] for P in (1, 3))
    R["stages"]["S0b_gate"] = rec
    save()
    if not rec["ok"]:
        fatal("S0b gate failed: loop verification or generation on tiny model did not pass")


# ----------------------------------------------------------------------------- S1
def s1_download():
    from huggingface_hub import snapshot_download
    t = time.time()
    path = snapshot_download(REPO, revision=REVISION, ignore_patterns=["mtp.safetensors", "*.md"])
    dl = time.time() - t
    t = time.time()
    h = hashlib.sha256()
    with open(os.path.join(path, SHARD), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    ok = h.hexdigest() == SHARD_SHA256
    R["stages"]["S1"] = {"path": path, "download_s": dl, "hash_s": time.time() - t, "sha256_ok": ok,
                         "bytes": os.path.getsize(os.path.join(path, SHARD))}
    save()
    if not ok:
        fatal("shard sha256 mismatch")
    return path


# ----------------------------------------------------------------------------- model helpers
def load(path, P):
    import transformers
    mem_reset()
    t = time.time()
    model, last = None, None
    for cls in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM"):
        C = getattr(transformers, cls, None)
        if C is None:
            continue
        try:
            # NOTE (found offline 2026-11-24): from_pretrained(..., text_config={"loop_num_passes": P}) is silently
            # overridden by the checkpoint's loop_config.num_passes in Inkling2LoopTextConfig.__post_init__, so every
            # load ran at P=3. Set BOTH fields on an explicit config object; V1-V5 verify the effect structurally.
            cfg = transformers.AutoConfig.from_pretrained(path)
            tcfg = getattr(cfg, "text_config", cfg)
            tcfg.loop_num_passes = P
            if isinstance(getattr(tcfg, "loop_config", None), dict):
                tcfg.loop_config = dict(tcfg.loop_config, num_passes=P)
            model = C.from_pretrained(path, config=cfg, dtype=dtype(), device_map=ARGS.device)
            break
        except Exception as e:
            last = f"{cls}: {e!r}"[:800]
    if model is None:
        raise RuntimeError(last)
    model.eval()
    sync()
    return model, cls, time.time() - t


def text_config(model):
    c = model.config
    return getattr(c, "text_config", c)


def decoder_layers(model):
    """(index, module) for the 24 stored text decoder layers (they carry no layer_idx attribute)."""
    for m in model.modules():
        if type(m).__name__ == "Inkling2LoopTextModel":
            return list(enumerate(m.layers))
    raise RuntimeError("Inkling2LoopTextModel not found")


def tok_and_prompts(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    here = os.path.dirname(os.path.abspath(__file__))
    stim = json.load(open(os.path.join(here, "diagnostic_stimuli.json")))
    return tok, stim


def encode(tok, s):
    import torch
    return torch.tensor([tok.encode(s, add_special_tokens=False)], device=ARGS.device)


# ----------------------------------------------------------------------------- verification
def verify(model, tok, stim, P):
    import torch
    out = {}
    tc = text_config(model)
    lc = getattr(tc, "loop_config", None)
    out["V1_config"] = {"loop_num_passes": getattr(tc, "loop_num_passes", None),
                        "is_varloop": lc.get("is_varloop") if isinstance(lc, dict) else None,
                        "total_num_hidden_layers": getattr(tc, "total_num_hidden_layers", None),
                        "loop_start": getattr(tc, "loop_layer_index_start", None),
                        "loop_end": getattr(tc, "loop_layer_index_end", None)}
    layers = decoder_layers(model)
    counts = {}
    hooks = [m.register_forward_pre_hook(lambda mod, a, idx=i: counts.__setitem__(idx, counts.get(idx, 0) + 1))
             for i, m in layers]
    gate_counts = {"calls": 0}
    gate_mods = [m for m in model.modules()
                 if "MessageGate" in type(m).__name__ or "MessageAttentionResidual" in type(m).__name__]
    hooks += [m.register_forward_pre_hook(lambda *a: gate_counts.__setitem__("calls", gate_counts["calls"] + 1))
              for m in gate_mods]
    ids = encode(tok, stim["canary"][0])
    with torch.no_grad():
        o = model(input_ids=ids, use_cache=True, output_hidden_states=True, logits_to_keep=1)
    for h in hooks:
        h.remove()
    expect = {i: (P if LOOP_START <= i < LOOP_END else 1) for i in range(N_LAYERS)}
    out["V2_layer_visits"] = {"n_layer_modules": len(layers), "observed": {str(k): v for k, v in sorted(counts.items())},
                              "total": sum(counts.values()), "expected_total": 12 + 12 * P, "ok": counts == expect}
    exp_msg = 60 * (P - 1)   # per extra pass: 12 loop layers x (4 message gates + 1 message attention residual)
    out["V3_message_path"] = {"n_modules": len(gate_mods), "calls": gate_counts["calls"], "expected": exp_msg,
                              "ok": len(gate_mods) > 0 and gate_counts["calls"] == exp_msg}
    cache = getattr(o, "past_key_values", None)
    n_cache = len(cache.layers) if cache is not None and hasattr(cache, "layers") else None
    exp_cache = N_LAYERS + 12 * (P - 1)
    out["V4_cache_layers"] = {"observed": n_cache, "expected": exp_cache, "ok": n_cache == exp_cache}
    hs = getattr(o, "hidden_states", None)
    n_hs = len(hs) if hs is not None else None
    out["V5_hidden_states"] = {"observed": n_hs, "expected_one_of": [exp_cache, exp_cache + 1], "ok": n_hs in (exp_cache, exp_cache + 1)}
    out["V6_fingerprint"] = fingerprints(model, tok, stim)
    out["V6_repeatable"] = fingerprints(model, tok, stim) == out["V6_fingerprint"]
    out["all_ok"] = all(out[k]["ok"] for k in ("V2_layer_visits", "V3_message_path", "V4_cache_layers", "V5_hidden_states")) \
        and out["V6_repeatable"] and out["V1_config"]["loop_num_passes"] == P
    return out


def fingerprints(model, tok, stim):
    import torch
    fps = []
    with torch.no_grad():
        for c in stim["canary"]:
            logits = model(input_ids=encode(tok, c), use_cache=False, logits_to_keep=1).logits[0, -1].float()
            top = torch.topk(logits, 20)
            blob = json.dumps([top.indices.tolist(), [round(x, 2) for x in top.values.tolist()]])
            fps.append(hashlib.sha256(blob.encode()).hexdigest()[:16])
    return fps


# ----------------------------------------------------------------------------- throughput
def prefill_tps(model, tok, text, reps=3):
    import torch
    ids = encode(tok, text)
    ts = []
    with torch.no_grad():
        for _ in range(reps):
            sync()
            t = time.time()
            model(input_ids=ids, use_cache=True, logits_to_keep=1)
            sync()
            ts.append(time.time() - t)
    ts.sort()
    med = ts[len(ts) // 2]
    return {"tokens": int(ids.shape[1]), "median_s": med, "tok_s": ids.shape[1] / med, "peak_mem_gb": mem_peak_gb()}


def decode_tps(model, tok, text, batch, new_tokens):
    import torch
    ids = encode(tok, text).repeat(batch, 1)
    sync()
    t = time.time()
    with torch.no_grad():
        model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=new_tokens,
                       min_new_tokens=new_tokens, do_sample=False)
    sync()
    dt = time.time() - t
    return {"batch": batch, "new_tokens": new_tokens, "s": dt, "agg_tok_s": batch * new_tokens / dt,
            "peak_mem_gb": mem_peak_gb()}


def nocot_forward(model, tok, stim):
    import torch
    item = stim["nocot"]
    ids = encode(tok, item["prompt_nocot"])
    sync()
    t = time.time()
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    sync()
    dt = time.time() - t
    lp = torch.log_softmax(logits, -1)
    vals = {nm: lp[i].item() for nm, i in item["candidate_first_ids"].items()}
    best = max(vals, key=vals.get)
    return {"s": dt, "prompt_tokens": int(ids.shape[1]), "argmax_candidate_is_answer_DIAGNOSTIC_ONLY": best == item["answer"],
            "candidate_mass": float(torch.exp(torch.logsumexp(torch.tensor(list(vals.values())), 0)))}


def cot_generation(model, tok, stim, which, max_new):
    import torch
    item = stim["cot"][which]
    ids = encode(tok, item["prompt_cot"])
    torch.manual_seed(1234)
    sync()
    t = time.time()
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new,
                             do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
    sync()
    dt = time.time() - t
    gen = out[0, ids.shape[1]:]
    text = tok.decode(gen, skip_special_tokens=False)
    n = int(gen.shape[0])
    th_start = text.find("<|content_thinking|>")
    th_end = text.find("<|end_message|>", th_start + 1) if th_start >= 0 else -1
    think_tokens = len(tok.encode(text[th_start:th_end], add_special_tokens=False)) if th_start >= 0 and th_end > 0 else None
    return {"k": item["k"], "max_new": max_new, "generated_tokens": n, "thinking_tokens_approx": think_tokens,
            "s": dt, "tok_s": n / dt if dt > 0 else None, "hit_cap": n >= max_new,
            "has_thinking": th_start >= 0, "has_answer_line": "ANSWER:" in text,
            "text_head": text[:400], "text_tail": text[-300:]}


# ----------------------------------------------------------------------------- main
def run_P(path, tok, stim, P):
    rec = R["per_P"].setdefault(str(P), {})
    model, cls, load_s = load(path, P)
    rec.update({"class": cls, "load_s": load_s, "mem_after_load_gb": mem_alloc_gb()})
    save()
    rec["verify"] = verify(model, tok, stim, P)
    save()
    if not rec["verify"]["all_ok"]:
        # never collect throughput/memory under an unverified loop count (owner instruction 2026-11-24)
        R["errors"].append({"P": P, "error": "loop verification failed on the real checkpoint; measurements skipped"})
        rec["measurements_skipped"] = "loop verification failed"
        del model
        gc.collect()
        mem_reset()
        save()
        return
    rec["prefill_585"] = prefill_tps(model, tok, stim["cot"][0]["prompt_cot"])
    rec["prefill_long"] = prefill_tps(model, tok, stim["long_prefill_text"], reps=2)
    rec["prefill_tok_s"] = rec["prefill_585"]["tok_s"]
    save()
    rec["decode"] = []
    for b in ARGS.batches:
        if not guard(f"P{P}-decode-b{b}", ARGS.decode_guard_s):
            break
        try:
            rec["decode"].append(decode_tps(model, tok, stim["cot"][0]["prompt_cot"], b, ARGS.decode_tokens))
        except oom_types() as e:
            rec["decode"].append({"batch": b, "oom": str(e)[:200]})
            mem_reset()
        save()
    rec["decode_tok_s"] = {str(d["batch"]): d["agg_tok_s"] for d in rec["decode"] if "agg_tok_s" in d}
    rec["nocot"] = nocot_forward(model, tok, stim)
    save()
    rec["cot"] = []
    for which, cap in zip((0, 1), ARGS.cot_caps):
        if not guard(f"P{P}-cot{which}", 120 + cap / 5):
            break
        rec["cot"].append(cot_generation(model, tok, stim, which, cap))
        save()
    rec["peak_mem_gb"] = mem_peak_gb()
    if P == max(ARGS.passes_list) and 3 in ARGS.passes_list and P != 3 and guard("S3", 300):
        text_config(model).loop_num_passes = 3
        R["stages"]["S3_reconfigure_to_3"] = {"from": P, "fingerprint": fingerprints(model, tok, stim)}
    del model
    gc.collect()
    mem_reset()
    save()


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gcs", default="")
    ap.add_argument("--deadline-epoch", type=float, required=True)
    ap.add_argument("--passes", default="1,3,5")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--local-model", default="", help="skip S0b/S1 and load this directory (offline validation)")
    ap.add_argument("--small", action="store_true", help="tiny workloads for offline validation")
    ARGS = ap.parse_args()
    ARGS.passes_list = [int(x) for x in ARGS.passes.split(",")]
    ARGS.batches = (1, 2) if ARGS.small else (1, 4, 8)
    ARGS.decode_tokens = 4 if ARGS.small else 128
    ARGS.cot_caps = (4, 8) if ARGS.small else (1024, 4096)
    ARGS.decode_guard_s = 5 if ARGS.small else 300
    os.makedirs(os.path.dirname(os.path.abspath(ARGS.out)), exist_ok=True)

    s0_env()
    if ARGS.local_model:
        path = ARGS.local_model
        R["stages"]["S1"] = {"skipped": "local model (offline validation)", "path": path}
    else:
        try:
            s0b_gate()
        except SystemExit:
            raise
        except Exception as e:
            fatal(f"S0b gate exception: {e!r}"[:3000])
        path = s1_download()
    tok, stim = tok_and_prompts(path)
    R["stages"]["V0_render"] = {"prompt_tokens_cot": len(tok.encode(stim["cot"][0]["prompt_cot"], add_special_tokens=False)),
                                "expected_cot": stim["cot"][0]["expected_tokens"]}
    save()
    n_ok = 0
    for P in ARGS.passes_list:
        if not guard(f"P{P}", 60 if ARGS.small else 900):
            continue
        try:
            run_P(path, tok, stim, P)
            n_ok += 1
        except Exception as e:
            R["errors"].append({"P": P, "error": repr(e)[:2000], "traceback": traceback.format_exc()[-3000:]})
            save()
            mem_reset()
    if "S3_reconfigure_to_3" in R["stages"] and "3" in R["per_P"]:
        fresh = R["per_P"]["3"].get("verify", {}).get("V6_fingerprint")
        R["stages"]["S3_reconfigure_to_3"]["matches_fresh_P3"] = fresh == R["stages"]["S3_reconfigure_to_3"]["fingerprint"]
    R["finished"] = time.time()
    R["wall_s"] = R["finished"] - R["started"]
    save()
    if n_ok == 0:
        fatal("no loop count completed")


if __name__ == "__main__":
    main()
