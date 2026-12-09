# Provenance of the bundled measurements

The paper is only as good as the files it reads. This documents where each
directory under `data/raw/` came from, what was run, and what was changed before
publication.

## Summary

| property | value |
|---|---|
| measurement host | one workstation, AMD Ryzen 9 9950X, one NVIDIA CMP 170HX |
| measurement date | 8 December 2026 |
| inference build | llama.cpp b12818, commit `a38695013`, CUDA 12.8 |
| model | Qwen-family, 27.3 B parameters, Q4_K_M, 16 994 361 344 bytes |
| serving flags | q4_0 K and V cache, flash attention, 262 144 context |
| transformations before publication | two path prefixes replaced with placeholders; nothing else |

## Per-directory

| directory | produced by | notes |
|---|---|---|
| `lane-sweep7b/` | `llama-bench` one-forward sweep, `-p 1,2,4,9,17,33 -n 0 -d 0,2048 -r 10` | the fit input. Rows 2 and 4 are the held-out test points. `verify_deep.jsonl` is the same pass at 8192 tokens of KV. |
| `lane-sweep10/` | serving lane with `--spec-type draft-dflash2 -md <drafter> --spec-draft-n-max 8`, probes of 400 generated tokens | acceptance curve, `tok/step` on agent prose, and the dense-vs-speculative concurrency comparison |
| `hetero/` | `llama-batched-bench -npl 1..32 -npp <list> -ntg 64`, see `measurement/hetero_bench.sh` | the multi-tenant regime. `scale3.jsonl` is the excluded non-monotone run and is kept, not deleted. |
| `pass-probe/` | `measurement/passprobe.cu`, one buffer swept 8–34 GB | the 1482 GB/s ceiling and the chunk-size penalty that explains the 639 GB/s weight read |
| `kerv/` | kerv's own Triton kernels, unmodified, medians of 11 trials × 20 launches | `measured.json` is the one-call-at-a-time ladder, kept to price launch overhead |
| `prefix/` | HTTP probe against the serving lane, 3970-token prompt | only counts and timings; no prompt text or completion is stored |
| `cache/` | serving lane, per-depth draft acceptance | used by the admission controller |
| `dispatch/` | `src/bench_transport.py` on the serving workstation, medians of 11 trials (2000 calls, 5 spawns per trial) | the two hook crossings. Hardware-dependent by construction: re-run it on another machine and the ratio moves. |
| `served-lane/` | the serving lane's HTTP API, its own `timings` fields | the law against a live server: concurrency, prompt/predicted split, prefill curve, one slot |
| `served-placement/` | `measurement/served_placement.py`, lane restarted into each placement; `ops/work/pool-ceiling-20261208/probe.sh` for `-c 524288` | slots × drafter × pool matrix, per-call latency, prefix reuse, tool-call wall, and the measured per-slot context cap with its residency cost |
| `served-checkpoint/` | `measurement/served_checkpoint.py` with `-lv 4`, `-ctxcp 32 0 1`; `measurement/state_copy_probe.cu` at four sizes and five repeats; `nvidia-smi` and the PCIe sysfs attributes | the per-phase trace, the recurrent-state arithmetic, five restore→create windows, the five-way copy probe, the size sweep, the marginal cost of a larger checkpoint, the link's generation and width, and the flag that removes the copy. All rates are decimal GB/s. |

## What was changed, and what was not

Two files (`lane-sweep7b/verify.jsonl`, `lane-sweep7b/verify_deep.jsonl`)
contain a `model_filename` field with an absolute path. Those prefixes were
replaced with `<MODEL_STORE>`, `<LLAMA_CPP>` and `<HOME>` before checksums were
taken. The substitution is exact-string and touches no numeric field.

Everything else is byte-identical to what the tools wrote, including the build
commit, the device and CPU model strings and the full flag set. `data/SHA256SUMS`
covers the published bytes and `tests/test_contract.py` verifies them on every
test run, so an edited measurement fails the suite.

## What is deliberately absent

* No prompt text, completion, or conversation. The probes recorded token counts.
* No credentials, environment dumps, or shell history.
* No original absolute paths, hostnames, IP addresses other than loopback, MAC
  addresses, or device UUIDs.
* No measurement from the RTX 3060 that was off the bus during this work, and
  no simulation standing in for it.

## Reproducing on other hardware

`docs/MEASUREMENT.md` has the exact invocations. The coefficients will differ:
`W` is the weight bytes divided by the feed, so a card with a different feed
gets a different fixed cost, and the paper's claim is about the form of the law
and the method, not about the constants transferring verbatim.
