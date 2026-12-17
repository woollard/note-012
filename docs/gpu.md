# GPU validation and reruns (workflows G and H)

None of this was executed while preparing the public repository. Everything below runs on your own hardware,
at your own cost, after your own explicit approval.

## What a run needs

- A CUDA GPU with enough memory for the bf16 checkpoint. The original run used one NVIDIA RTX PRO 6000
  Blackwell (96 GB).
- The `gpu` dependency group in a fresh environment: `pip install '.[gpu]'`. The original VM used the
  `torch==2.9.1+cu129` build. To match it exactly, install torch from the PyTorch CUDA 12.9 index first. The frozen
  runner refuses any version other than torch 2.9.1 and transformers 5.24.0.
- Network access to download the pinned checkpoint, about 19.5 GB. The runner downloads revision
  `c90921bd5f78df6c8168173b9f8a3a850320c594` of the upstream repository named in `n12b/MANIFEST-n12b-v1.json`.
  It verifies the main shard's sha256 and the tokenizer's sha256, and stops on any mismatch. The model is public;
  an access token is optional (see `.env.example`).

## Approvals and safeguards

`experiment/run_gpu.py` refuses to run when:
- `execution.json` does not have the mode's approval set to `true` (`gpu-smoke` or `public-rerun-full`);
- `--download-weights` is missing (smoke and full);
- for the full protocol, `--confirm-full "n12b-v1 full rerun"` is missing;
- the output directory is not a new directory under `runs/`, or is inside `runs/n12b/` or `runs/pilot/`;
- no NVIDIA driver is found.

In every mode, the wrapper:
- never passes `--gcs` (nothing is uploaded);
- points `--resume-dir` at an empty location, so no earlier data is ever merged;
- sets `USE_HUB_KERNELS=NO`, as on the original VM.

`--dry-run` performs all of these checks and prints the command without running anything.

## G. Smoke validation

```bash
python3 experiment/run_gpu.py smoke --out runs/public-smoke-1 --download-weights
```

This is the frozen runner's `--small` configuration:
- S0: environment;
- S0b: a gate on a tiny model built from the real config;
- S1: download and hash check;
- C0 on 6 validation items, with determinism checks for 2 items at P = 3 and P = 5;
- 10 C1 items and 5 C2 items.

Check `runs/public-smoke-1/results.json`: `C0.pass`, `C0.max_abs_logit`, `integrity.ok` and
`tokenizer_check.ok`. On different hardware, drivers or kernels, **bitwise** identity is not expected. The frozen
gate is a tolerance (`n12b/acceptance_criteria.json`), and only a passing C0 makes the readouts interpretable.

## H. Full rerun

```bash
python3 experiment/run_gpu.py full --out runs/public-rerun-1 --download-weights --confirm-full "n12b-v1 full rerun"
python3 -I tools/analyze_n12b.py runs/public-rerun-1 > runs/public-rerun-1/ANALYSIS.json
```

This is the complete frozen protocol: C0, then C1 and C2, in the pre-registered order, with the 150-minute
deadline guard. The runner writes one atomic JSON line per item and flushes every 64 items. After an
interruption, a resumed session must be set up by hand (`n12b/run_n12b.py --resume-dir`, protocol section 10);
the wrapper never resumes automatically.

A new run is a new session. It is not the n12b-v1 execution, and its results should not be pooled with the
original records.

## Tiny model (offline, CPU)

Two of the frozen tests (`tests/test_n12b_shared_forward.py` and `tests/test_n12b_runner_resume.py`) and the
`tiny` mode run on a tiny random-weight model. It keeps the real layer count, loop range and attention layout.
Build it, without downloading anything, from a directory that holds the pinned revision's `config.json` and
tokenizer files (no weights):

```bash
python3 experiment/build_tiny_model.py --config-dir PATH
python3 -I -m unittest discover -s tests -p 'test_n12b_shared_forward.py'
python3 experiment/run_gpu.py tiny --out runs/public-tiny-1
```

The original tiny model's random weights are not redistributed. A rebuilt tiny model therefore gives different
numbers from `n12b/offline_shared_forward_check.json`. The test's assertions, however, are about equality between
the shared and the independent forward. These tiny-model steps were not executed while preparing this repository.
