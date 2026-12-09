# Which placement wins

Three captures taken from the same live `llama-server` as `../served-lane/`, on
8 December 2026. `served-lane` priced one lane as it happened to be started.
This directory answers the question that leaves open: of every configuration
the same binary and the same weights admit, which one is fastest, for which
workload, and what none of them can beat.

A placement is (slots, drafter, context pool). Every row below was measured by
restarting the lane into that placement, never by reasoning about it.

## Lane under test

| setting | value |
|---|---|
| alias | `qwen38-27b-cyber` |
| binary | `llama.cpp` b12818 (`build-b12488-ckpt`) |
| model | 27.3 B, 4.98 bpw, 65 layers, 4 KV heads |
| GPU | CMP 170Hx, 1410 MHz, 27 787 MiB resident |
| endpoint | `http://127.0.0.1:8082/v1/chat/completions` |

## Files

| file | produced by | contents |
|---|---|---|
| `matrix.json` | `measurement/served_placement.py` | every placement: one stream, four and eight concurrent requests, eight 30-token calls; the GPU duty sample; the KV budget by pool size |
| `prompt.json` | `measurement/served_placement.py` | the fixed per-request charge under every flag that could have moved it, prefix reuse at 1.5 k / 12 k / 32 k, and the prompt-scaling fit |
| `toolcalls.json` | `measurement/served_placement.py` | one tool call at a time, per placement, with acceptance and rows per pass |
| `pool-524288.log` | the same lane with `-c 524288` | four lines: the training-context warning, the per-slot cap before init |
| `pool-524288.out` | that lane, probed | health, `/props`, and `nvidia-smi` residency at request and at canonical |

Each file is the shape `src/served_placement.py` reads. `src/reproduce.py`
regenerates the summary from them without a GPU.

## Four findings

1. **Batching pays only with the drafter off.** Eight slots reach 2.63× plain
   and 1.23× with the drafter attached, because the drafter already fills each
   pass with its own rows and leaves no idle bandwidth for a second sequence.
2. **The fastest single stream and the fastest aggregate are different
   placements.** One slot with the drafter wins one stream (66.6 tok/s); eight
   slots plain wins aggregate (86.8 tok/s).
3. **Every request pays a fixed charge** of about 244 ms plain and 353 ms with
   the drafter. It does not move with batch size, micro-batch, KV type, context
   size, the projector, or the build. The GPU is 100 % busy at 1410 MHz
   throughout it, which the first capture read as work; the trace in
   `../served-checkpoint/` shows it is a host-link transfer of the recurrent
   state, and the card is busy because the transfer is issued from it, not
   because the kernel is slow (device-to-device, the same bytes move in
   0.239 ms).
4. **`-np N` divides the context pool.** Eight slots at a 262 144 pool leave
   32 768 tokens each, and a turn of that size is rejected (HTTP 400) because
   the template is charged on top. By bytes a 524 288 pool fits, and at
   `-np 8` it would be 65 536 per slot, but a single slot cannot exceed the
   trained 262 144: `-c 524288` at `-np 1` loads, returns 262 144 from
   `/props`, and costs 6.5 GiB of residency for no extra context
   (`pool-524288.log`, `pool-524288.out`).

## Reproducing

    python3 measurement/served_placement.py \
        --restart-cmd 'systemctl --user restart lab-lane' \
        --placement 1:none 1:draft8 4:none 8:none

The driver cannot change a server's flags, because how a server is launched is
not portable. Supply the command that restarts yours into the placement whose
flags you have already set.

    python3 src/served_placement.py --json tables/served_placement.json
