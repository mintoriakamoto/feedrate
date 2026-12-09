---
name: feedrate
description: >
  The measured cost law for bandwidth-bound LLM inference on this class of
  hardware, and the admission policy it implies. Load when a question involves
  tokens per second, batching, batch size, speculative decoding throughput,
  KV-cache cost, GPU memory bandwidth, serving capacity, cost per token,
  "how many requests per GPU", "why is decode slow", or sizing a fleet for a
  decision-rate or token-rate claim. Gives measured constants (fixed pass
  26.58 ms, marginal row 0.85 ms at M=9, phase boundary 31.9 rows), the
  multi-tenant correction (boundary 21.9, row price 3.4x), and the arithmetic
  that prices a decisions-per-second claim in cards. Triggers: cost model,
  roofline, MBU, batch sizing, continuous batching, speculative acceptance,
  prefill vs decode, kerv, pass pricing.
license: MIT
---

# Feedrate

One forward pass of a bandwidth-bound decoder costs a **fixed read of the
model's immutable weights** plus a linear and a quadratic term in the rows that
ride along:

```
T(M) = 26.5776 + 0.384762·M + 0.0260758·M²   ms        M* = 31.93 rows
```

Fitted on `llama-bench` verify passes (rows 1, 9, 17, 33 at depth 0), with rows
2 and 4 held out and predicted at −4.7 % and +13.5 %. The fixed term is
16 994 361 344 B ÷ 639.4 GB/s, so it is a weight read, not a fitted intercept.

## When this changes an answer

* Someone quotes tokens/s without saying whether it was one stream, a batch, or
  a repeated block. The same card measures 246 t/s on a repeated block and
  91 t/s on diverse agent prose.
* Someone sizes a cluster for tokens/s by dividing a single-stream rate. The law
  says capacity is **rows per pass**, and the marginal row is 25–31× cheaper
  than a pass.
* Someone assumes a batch is a batch. It is not: foreign rows cost 3.4× more
  than rows from one sequence's draft chain, and the boundary falls from 31.9
  to 21.9 rows.
* Someone compares a language decoder's bandwidth to a decision kernel's. The
  decoder pays dequantisation, matvec and KV; the decision kernel does not.
* Someone reports a multiplier for "faster tool calls". Price the three terms
  separately: the model writing the call dominates, the decision is 10^4 below
  it, and only the transport is a harness property.
* Someone asks whether batching will speed up *their* server. Read
  `total_slots` before quoting 4.34×. One slot measures 1.01×, and the batching
  gain costs context per slot.

## On a live lane

Measured through the API of a lane on the same card, one slot, dflash2 drafter,
`--spec-draft-n-max 8`:

| quantity | value | meaning |
|---|---:|---|
| served decode, drafter | 150.2 tok/s | one stream; the drafter fills ~7.7 rows a pass |
| served pass, ~7.7 rows | 28.5 ms | the law says 31.1 ms, so 8.8 % high |
| served pass rows | 7.7 rows | `passes = predicted_n − accepted`; one base row plus drafts |
| prefill at 22k tokens | 933 tok/s | 6.2× the decode rate, and a separate charge |
| prefill fixed cost | 384 ms | intercept of the prompt-time fit |
| prompt tax, cache hit | 293 ms | charged for four new tokens |
| of which a context checkpoint | 116.4 ms | 149.6 MiB of recurrent state, saved at the position just restored |
| checkpoint, per byte | 1.35 GB/s | 3 sizes divide by one rate; 80 % of a raw host copy, 1.24× it |
| same checkpoint, +21.3 MiB | +29.6 ms | 1.51 GB/s marginal: the price tracks the bytes |
| same buffer, device to device | 0.239 ms | 655 GB/s: the card is 390× faster than the link |
| same buffer, device to host | 93.6 ms | 1.68 GB/s, and pinned, pageable and 96-piece agree at 150 MiB |
| PCIe link | 2.0 x4 | x16 card in a x4 port; x16 Gen2 would cost 29.2 ms, Gen1 x16 58.4 |
| host copy, 4 to 600 MiB | 1.67–1.68 GB/s | flat rate, so the link and not the call shape is the ceiling |
| `--cache-ram 0` | 293 ms | keeps the checkpoint, loses the cache: worse than 242 |
| prompt tax with `-ctxcp 0` | 80.6 ms | 3.0× less; the flag removes the copy |
| one drafted call | 510 ms | 326 ms with `-ctxcp 0` (1.56×) |
| eight drafted calls | 4077 ms | 2550 ms with `-ctxcp 0` (1.60×) |
| prefix reuse with `-ctxcp 0` | 1103 ms | against 245.9 ms with checkpoints; 4.5× worse |
| pool ceiling per slot | 262144 | `n_ctx_train`; `-c 524288` loads, returns 262144, wastes 6.5 GiB |
| concurrency, one slot | 1.01× | eight concurrent requests queue: slowest is 8.0× fastest |
| best split with drafter | 4 streams, 1.82× | arithmetic on the law; a quarter of the context each |
| eight real calls | 6186 ms | the three-term price says 2856 ms serial, so 2.2× optimistic |

The law transfers to a real server: fitted on `llama-bench` verify passes, it
predicts this lane's pass to under 9 %. What does not transfer is the batch
gain, because a slot flag decides whether rows from different requests can
share a pass, and the prompt tax, because the three-term price has no prompt
term at all.

The prompt tax is a **context checkpoint**, not server plumbing. The server's
`-lv 4` trace splits one four-token request: 116.4 ms of the 246.4 ms prompt
eval is a copy of the recurrent state, 149.626 MiB, created at the exact
position it was restored from one millisecond earlier. 48 of 65 layers are SSM,
and 6144 × 128 × 4 bytes × 48 plus conv state is 148.5 MiB at f32, 0.75 % from
the reported size.

The copy leaves the device. A probe on the same card moves that buffer
device-to-device in 0.239 ms (655 GB/s) and device-to-host in 93.6 ms
(1.68 GB/s). The checkpoint's three measured sizes divide by one rate —
149.6 MiB in 116.4 ms, 180.7 in 142.2, 202.0 in 155.2, all 1.35 GB/s, 80 % of
a raw copy — and growing the checkpoint by 21.3 MiB costs 29.6 ms more, which
is 1.51 GB/s. Both independent measurements land on the link.

The link is PCIe 2.0 x4: an x16 card in a port wired x4, so this slot cannot
be widened. In a x16 Gen2 slot the charge would be 29.2 ms; if the endpoint's
Gen1 capability register is real, 58.4 ms — either way with prefix reuse
intact, where `-ctxcp 0` buys 161 ms by deleting the cache. `--cache-ram 0`
does not move it in-device; it keeps the checkpoint and loses the cache.

`-ctxcp 0` removes it and costs prefix reuse, because for a hybrid SSM model the
checkpoint *is* the prefix cache. Re-prefilling costs 0.93 ms a token, so the
161 ms buys 173 tokens of shared prefix. Under ~175 tokens shared, disable it;
over that, keep it. Number of checkpoints is not the lever (`-ctxcp 1` still
pays 245.8 ms), and neither is `-cms` (246.0 ms at `-cms 100000`).

## Measured constants

| quantity | value | meaning |
|---|---:|---|
| fixed pass `W` | 26.5776 ms | one read of the weights at 639 GB/s |
| row price `a` | 0.384762 ms/row | KV plus the linear parts of the forward |
| attention `b` | 0.0260758 ms/row² | grows with rows per row |
| boundary `M*` | 31.93 rows | where `b·M² = W` |
| marginal row at 9 | 0.854 ms | 31 rows for the price of one pass |
| multi-tenant `W` | 25.5126 ms | same pass, independent binary, 4 % apart |
| multi-tenant `a` | 1.31465 ms/row | 3.4× the single-sequence price |
| multi-tenant `M*` | 21.90 rows | lower, because foreign rows cost more |
| read ceiling | 1482 GB/s | one kernel, any buffer size, card idle |
| lane feed | 639 GB/s | 43 % of the ceiling; 43 % of the pass is compute |
| kerv `decide_z` | 764.9e9 rows/s = 956.1 GB/s | a kernel with no shared weights |
| kerv launch overhead | 11.8 µs | why one timed call understates by 54 % |
| 8e12 decisions/s | 10.5 cards | arithmetic at 1.25 B/decision |
| eight tool calls, batched | 658.7 ms | 559.1 ms of it is the model writing them |
| generation share | 84.9 % | with a per-call subprocess hook; 100 % in-process |
| decision share | 1.6e-9 % | one row per call at 764.9e9 rows/s |
| in-process dispatch | 30.7 ns/call | measured on this workstation |
| interpreter spawn | 12.438 ms/spawn | the floor for any per-call subprocess hook |

Depth is not the dominant term: at 8192 tokens of KV the 9-row pass is 33.71 ms
against 31.91 ms at depth 0, +5.6 %.

## Commands

The artifact is on PATH as `feedrate` when installed:

```sh
feedrate law                    # refit from data/raw/lane-sweep7b
feedrate multi                  # the multi-tenant regime and its errors
feedrate admission --regime multi
feedrate kerv                   # zero-weight limit, cards, pass bridge
feedrate tools                  # a tool-call workload priced in three terms
feedrate transport              # time dispatch against a spawn
feedrate served                 # the law against a live lane's timings
feedrate placement              # which placement wins, and the floor
feedrate checkpoint             # the charge named, and the flag that removes it
feedrate check                  # every quoted number, with tolerances
feedrate test                   # 73 contract assertions
feedrate where                  # the checkout this resolves to
feedrate paper                  # the number table the paper cites
```

No GPU, no network, no dependencies. `feedrate where` gives the checkout
path; `PAPER.md` there is the full argument, `docs/MEASUREMENT.md` the exact
invocations.

## How to use the law in an answer

1. Read the workload before the number. One sequence or many? Speculative or
   dense? Repeated block or diverse prose?
2. Price a pass, then a row. `T(M)` for the pass, `a + 2bM` for the marginal
   row. Never multiply a single-stream rate by a batch size.
3. Check the boundary. Below `M*`, widen the pass; above it, open another pass.
4. For foreign rows use the multi-tenant coefficients, not the single ones.
5. For a claim about decisions/s, convert to feed (`× bytes/decision`) and then
   to cards against a measured rate. Never accept an unmeasured multiplier.
6. For a tool-call claim, split generation, decision and transport, and say
   which one moved. If the answer is the transport, the model time is untouched.

## Failure modes this artifact exists to prevent

* **Throughput without a workload label.** 167 t/s was predicted for four
  speculative 8-row turns; the correct multi-tenant figure is 91.1 t/s and the
  hardware measures 105.5 t/s. The prediction is withdrawn in the paper.
* **A throughput claim from a one-shot timing.** An 11.8 µs launch on a 21.9 µs
  kernel is a 54 % error. Medians of repeated launches, or nothing.
* **A fleet number treated as a demonstration.** 8e12 decisions/s needs
  10 TB/s of feed. That is 10.5 cards of this class; it is arithmetic.
* **Dropping a disagreeing point.** The 3-row multi-tenant run is non-monotone
  against 4 rows. It is excluded in code and printed as excluded, not deleted.
* **A number with no artifact.** Every quoted value maps to a file under
  `data/raw/` and a script under `src/`; `feedrate check` fails if one moves.
* **A multiplier that contradicts its own row.** One note printed ~50 ms before
  and 5.3 µs after a hook change and called it ~83,000×, which is 9,434×. The
  83,019× is 440 ms over 5.3 µs. Retracted here; `src/tool_pricing.py` prices it.

## Cite

`mintoriakamoto, "Feedrate: a measured cost law for bandwidth-bound
inference", 2026, github.com/mintoriakamoto/feedrate`. BibTeX in the
repository's `CITATION.cff`.
