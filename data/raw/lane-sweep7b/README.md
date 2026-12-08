# Sweep 7b — verify-forward cost curve and GPU residency proof

Run 2026-12-08T16:12–16:15 local. Replaces sweep 7, which produced no data for two
separate reasons (both fixed here, both recorded because they cost 20 minutes):

1. `sweep7.sh` piped `llama-bench ... | tee verify.json | python3 -c '...'`. The inline
   Python used `r[\"n_prompt\"]` inside single quotes, so Python saw a backslash before a
   quote and died with `SyntaxError: unexpected character after line continuation
   character` before reading one byte. That closed the pipe, `tee` took SIGPIPE and died,
   and `llama-bench`'s next stdout write killed the bench. Result: 0-byte JSON, rc 137,
   four minutes of GPU time lost. **Never pipe a producer through a parser that can fail;
   write the file, parse the file.**
2. `nsys` cannot attach on this machine at all: `nsys profile ... /bin/true` exits 2 and
   emits no `.nsys-rep`, printing `WARNING: NVML device at index 1 couldn't be initialized:
   Unknown Error` — NVML index 1 is the RTX 3060 that fell off the bus. See
   `nsys-inoperable.txt`. Kernel-level attribution needs the 3060 power-cycled first.

## The verify curve (llama-bench, one forward, `-r 10`)

`avg_ts` is `n_prompt / forward_time`, so **time per forward = n_prompt / avg_ts**.
The 4th column is that total; the 5th is per token.

| M | depth | t/s | ms / forward | ms / token |
|---:|---:|---:|---:|---:|
| 1 | 0 | 36.93 | 27.08 | 27.080 |
| 2 | 0 | 69.44 | 28.80 | 14.400 |
| 4 | 0 | 159.11 | 25.14 | 6.285 |
| 9 | 0 | 282.07 | **31.91** | 3.545 |
| 17 | 0 | 416.27 | 40.84 | 2.402 |
| 33 | 0 | 487.87 | 67.64 | 2.050 |
| 1 | 2048 | 36.70 | 27.25 | 27.245 |
| 2 | 2048 | 69.19 | 28.91 | 14.454 |
| 4 | 2048 | 158.93 | 25.17 | 6.292 |
| 9 | 2048 | 279.30 | 32.22 | 3.580 |
| 17 | 2048 | 412.90 | 41.17 | 2.422 |
| 33 | 2048 | 483.93 | 68.19 | 2.066 |
| 9 | 8192 | 267.01 | 33.71 | 3.745 |

Dense decode, `-b 1`, no speculation: **38.33 t/s at depth 0 (26.088 ms/token)**,
37.96 t/s at depth 2048 (26.347 ms/token).

## What it proves

**The step time is exactly one verify forward.** M=9 costs 31.91 ms. The lane's measured
spec step is 600 tokens / 75 steps at 251 t/s = **31.87 ms**. Agreement to 0.1%: the
DFlash2 draft head adds nothing measurable, it is hidden inside the verify forward's own
memory stalls.

**The fixed weight read is the wall.** 16,994,361,344 bytes / 27.08 ms = **628 GB/s =
40% of the card's 1.56 TB/s HBM**. Every extra verified token costs only
(31.91 − 27.08) / 8 = **0.60 ms**, so going from 1 to 9 tokens per step is 27 ms → 32 ms
(+18% time) for +800% tokens.

**Depth barely matters.** M=9 at depth 8192 is 33.71 ms vs 31.91 ms at depth 0 (+5.6%),
so the KV cache is not what the lane is paying for.

**The 8-token cap is not the fence it looked like.** At 0.60 ms marginal per token, raising
the draft block from 8 to 16 would take the step to ~36.7 ms and produce at most 16 tokens
(436 t/s) if acceptance held — worth ~1.7× if a block-16 head existed. It does not: the
head's trained block size is 8 and llama.cpp sets `n_draft_max = block_size - 1`.

## GPU residency (the "is this actually on the GPU" evidence)

- `gpu.pids.csv`: PID 286218 (the serving `llama-server`) → **27,850 MiB** in the 170HX.
  Resident with the model idle: 27,680 MiB.
- `gpu.decode.csv`: 100 samples at 20 Hz during a 400-token decode — 49 at 100% util,
  30 in the 84–99% band, 15 at 0% (the sampler outlived the request by ~0.75 s).
  Mean 83.3% over the window.
- SM clock **1410 MHz in every single sample** (the card's maximum), mem 1215 MHz,
  power 55.8 W idle → **230.9 W under decode** against a 250 W cap.
- `deep.json`: prefill 3970 tokens at 837.4 t/s, decode 400 tokens at **242.4 t/s**.

Compute is on the 170HX. The host thread that `ps` shows at 100% CPU is the single
main thread waiting on the GPU queue, not doing matmuls.

## Files

`verify.jsonl`, `verify_deep.jsonl`, `dense.jsonl` (`-o jsonl`, one object per test, so a
crash keeps completed rows), `server.log`, `deep.json`, `gpu.{idle,decode,pids}.csv`,
`nsys-inoperable.txt`, `sweep7b.log`.
