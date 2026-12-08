# Where the 639 GB/s goes: the card does 1482

Measured 2026-12-08 on the CMP 170HX with the serving lane stopped. Reproduce:

    nvcc -O3 -arch=sm_80 -o passprobe passprobe.cu
    ./passprobe 10 20

The lane of record reads its 16,994,361,344 bytes of weights in 26.58 ms,
which is **639 GB/s**. The 170HX is specified at 1.56 TB/s. Every serving knob
tried since (CUDA graphs, fusion, `MMQ_PREC=q4|q8`, `--no-op-offload`,
`GGML_OP_OFFLOAD_MIN_BATCH=1`, `--poll`, ubatch) moved that read by under 2 %,
so the open question was whether 639 is the card or the program.

It is the program.

## Three reads of the same buffer, at five sizes

The card is 40 GiB; the lane's weights are 16.994 GB. The first probe used 10 GB,
which could in principle be flattered by a smaller TLB working set, so the same
three measurements were repeated from 8 GB to 34 GB with the lane stopped
(`scales.sh`, `scales.log`):

| buffer | one kernel | 651 launches, 592 blocks | 651 launches, 2368 blocks | chunk |
|---:|---:|---:|---:|---:|
| 8 GB | 1486.2 | 926.9 | 1021.0 | 12.29 MB |
| 16 GB | 1480.2 | 1115.7 | 1134.8 | 24.58 MB |
| 24 GB | 1422.8 | 1207.7 | 1216.4 | 36.87 MB |
| 30 GB | 1477.2 | 1262.2 | 1264.4 | 46.08 MB |
| 34 GB | 1477.9 | 1285.3 | 1284.6 | 52.23 MB |
| **10 GB** | 1482.2 | 991.9 | 1052.0 | 15.36 MB |

Two independent facts fall out:

- **The read ceiling is flat at ~1480 GB/s (95 % of the 1.56 TB/s spec) from 8 GB
  to 34 GB.** There is no capacity penalty: filling 34 of 40 GB costs 0.5 % of
  bandwidth. So the whole immutable state plus the KV cache can stay resident
  without slowing the pass down — which is exactly what makes a pass-priced cost
  model possible on this card.
- **The chunked read climbs monotonically with chunk size** (927 → 1285 GB/s).
  It is not a fixed 29 % tax, it is a per-launch overhead amortised over the
  chunk. At the model's real shape — 16.994 GB in 651 chunks of 26.1 MB — the
  interpolated pure-read rate is **~1130 GB/s**, not 992.


## The decomposition

The lane's 639 GB/s is not one deficit, it is two:

| stage | GB/s | loss vs previous | cause |
|---|---:|---:|---|
| peak read, one kernel, any size | ~1480 | — | the card |
| same bytes at the model's 26 MB chunk size | ~1130 | **−24 %** | kernel granularity: ramp-up/down per launch, 651 times |
| the real decode step | 639 | **−43 %** | dequant (4.85 bpw) + FMA + KV traffic + graph breaks |

Keyed to the model's real shape (16.994 GB, 651 chunks of 26.1 MB, `W = 26.58 ms`):

| term | ms | share of W |
|---|---:|---:|
| bytes at the card's real ceiling (16.994 GB ÷ 1480 GB/s) | 11.48 | 43 % |
| kernel granularity (651 launches instead of 1) | 3.56 | 13 % |
| dequant + matvec + KV | 11.54 | 43 % |

So the "weight pass" the whole cost model is built on is **57 % memory and 43 %
compute**, and the compute half is the larger of the two recoverable pieces. The
granularity half is smaller than the 10 GB probe suggested, and it shrinks
further as tensors get bigger.

## The honest headroom

| intervention | W becomes | step at M=9 becomes | tokens/s at 4.49 tok/step |
|---|---:|---:|---:|
| nothing (today) | 26.58 ms | 31.9 ms | 141 |
| 1.31× from granularity only | 20.3 ms | 25.6 ms | 175 |
| 1.77× from compute-in-read only | 15.0 ms | 20.3 ms | 221 |
| both | 11.5 ms | 16.8 ms | 267 |

The last row assumes the two deficits are independent, which they are not — a
fused persistent kernel that keeps the weights in flight *and* does the matvec
without a second trip is the only way to collect both. That kernel does not
exist in this build. `GGML_CUDA_DISABLE_GRAPHS` and `GGML_CUDA_DISABLE_FUSION`
were both measured and both make things worse, which is consistent with the
runtime already having taken the cheap half of this.

## Why it matters for the computing form

A cost model that prices *passes* is only interesting because the pass is
fixed-cost. This probe shows the pass is **not** fixed-cost — it varies 2.3×
with kernel shape — so the unit of work on this machine is not "a pass" but
"a pass at a given granularity," and the scheduler that speaks in passes has to
carry the granularity in the same breath. That is the difference between a
roofline cartoon and a cost model you can schedule against.
