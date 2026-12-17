# Original infrastructure (documentation only)

This describes how the single n12b-v1 execution was provisioned, so that the record is understandable. Nothing
here is deployable. This repository provides no hosted infrastructure, no credentials, no cloud project and no
ongoing operational support. The original provisioning scripts are not published: they were written for one
private account. Every account-specific identifier below is a placeholder.

## Placeholders

| Placeholder | Meaning |
|---|---|
| `<PROJECT_ID>` | the private cloud project |
| `<SERVICE_ACCOUNT>` | the VM's service account (storage write access to the run bucket only) |
| `gs://<RUN_BUCKET>` | the private bucket that received code, status files and results |
| `<INSTANCE_NAME>` | the VM name |
| `<NETWORK>` | the default network of the project |

## Machine

| | |
|---|---|
| Provider | Google Cloud Compute Engine, Spot (preemptible) |
| Machine type | `g4-standard-48`: 1 × NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB) |
| Image | a Deep Learning VM image with torch 2.9.1+cu129, Python 3.12, NVIDIA driver 580.178.04 / CUDA 12.9 |
| Zones allowed | us-east1 and us-west1 (frozen protocol); the run went to us-west1-c |
| Hard cap | `--max-run-duration` 150 minutes per launch, plus an OS shutdown watchdog and the runner's deadline guards |

## Sequence (2026-11-25)

1. A local supervisor tried to create the Spot VM about every 11 minutes. The first eight tries (14:08–15:28 UTC)
   found no Spot capacity or were refused. The ninth created the VM at 15:39 UTC. This was one attempt in the
   protocol's sense: no session started before it, so there were no retries or resumes.
2. The VM's startup script installed the frozen `requirements-spike.txt` into a venv over the image's torch. It
   copied the code from the tagged bundle (`gs://<RUN_BUCKET>/<run>/code/`: `bench.py`,
   `diagnostic_stimuli.json`, `requirements-spike.txt`, `n12b_bundle.tar.gz`), set `USE_HUB_KERNELS=NO`, and
   started `n12b/run_n12b.py --out /var/n12/results.json --gcs gs://<RUN_BUCKET>/<run> --deadline-epoch ...`.
3. The runner made the following checks:
   - it checked the frozen files against the manifest;
   - it ran the S0b gate on a tiny model built from the downloaded config;
   - it downloaded the pinned checkpoint (65 s) and verified its sha256;
   - it verified the tokenizer;
   - it ran C0, then C1, then C2.

   It uploaded results after every block of 64 items. It finished at 16:27:50 UTC.
4. A teardown script copied the run directory back from the bucket, then deleted the VM (with its disk), the
   bucket and the service account. The records in
   `runs/n12b/run-20261125T153834Z/` are that copy. Their hashes are in `runs/n12b/RESULTS-MANIFEST.json`.

## Environment fixes the record mentions

- The image's `python3 -m venv` lacked `ensurepip`, so the venv was created `--without-pip`, with system site
  packages.
- The image's torchaudio did not load against the venv; a no-op import shim replaced it. torchaudio is not used.
- No `kernels` package was installed, and `USE_HUB_KERNELS=NO` was set. The tiny-model gate otherwise tried
  Hub-fetched kernels on the GPU.
- `causal_conv1d` was absent, so transformers used its reference PyTorch implementation (correct, slower).
- The pass count must be set on an explicit config object (see `spike/bench.py` `load` and
  `src/n12b/shared_forward.py` `set_passes`). The documented `text_config` override in transformers 5.24.0 is
  silently replaced by the checkpoint's `num_passes = 3`.

## Reproducing on your own infrastructure

Any machine with a suitable CUDA GPU will do. See `docs/gpu.md`. No cloud account, bucket or service account
is required: `experiment/run_gpu.py` runs the frozen runner locally and never uploads.
