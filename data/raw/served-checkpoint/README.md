# Half the fixed charge is a context checkpoint

One capture from the same live `llama-server` as `../served-placement/`, taken
8 December 2026. `served-placement` measured a fixed per-request charge of
about 244 ms that no server flag in its matrix moved. This directory names it:
a copy of the model's recurrent state into a context checkpoint, created at the
position that was restored one millisecond earlier.

## Lane under test

| setting | value |
|---|---|
| alias | `qwen38-27b-cyber` |
| binary | `llama.cpp` b12818 (`build-b12488-ckpt`) |
| model | 27.3 B, 4.98 bpw, 65 layers, 48 recurrent (SSM), 4 KV heads |
| GPU | CMP 170Hx, 1410 MHz |
| endpoint | `http://127.0.0.1:8082/v1/chat/completions` |
| trace | `-lv 4`, the server's own per-phase log |

## File

`capture.json` is produced by `measurement/served_checkpoint.py` with
`--ctxcp 32 0 1`, `--tool-calls 6 --burst 8`, and the `-lv 4` journal reshaped
into one contiguous request. It holds six things and no prompt text:

| key | contents |
|---|---|
| `lane` | the layer counts and SSM dimensions the arithmetic needs |
| `arithmetic` | the recurrent state computed from those, and the size the server printed |
| `trace` | five verbatim per-phase log lines plus their parsed stamp, one request |
| `trace_deltas_ms` | the gap between consecutive lines: which phase took how long |
| `placements` | `prompt_ms` per `-ctxcp` value on a short, a repeated long, and a varied long prompt |
| `canonical` | per-call latency, the eight-call wall and acceptance on the drafted one-slot lane |

`bus.json` is the second capture: the same 149.626 MiB moved five ways on the
same card (`copy-probe.out`, from `measurement/state_copy_probe.cu`), five
repeats of the device-to-device row (`d2d-runs.out`), the same path at 4, 37,
150 and 600 MiB (`scaling.out`) plus a full 4 MiB row (`small.out`), the PCIe
link it crosses, five restore→create windows in the canonical lane
(`restore-create.out`), three checkpoint sizes against the time each took, the
marginal cost of 21.3 MiB more checkpoint, and what `--cache-ram 0` did instead
(`cache-ram-0.log`, 23 lines, path-free, all five `prompt eval time` lines and
every checkpoint event with its timestamp).

Every rate in `bus.json` is decimal GB/s, bytes over 1e9. Read as GiB/s the same
rows are 1.056× smaller (655 → 612, 1.68 → 1.56), and a ratio across the two
units is meaningless.

`src/served_checkpoint.py` recomputes every published number from these files
without a GPU.

## Eight findings

1. **The checkpoint is 116.4 ms of a 246.4 ms prompt eval** — the median of
   five windows between a restore line and the next create line, spread 2.2 ms.
   It copies 149.626 MiB at the position `pos_min = 38`, the same position
   restored 0.02 ms earlier. On a fresh-prompt lane the server copies state it
   already has and the next request discards it. The window also contains the
   restore and four new tokens, so it is an upper bound on the save.
2. **The buffer is the recurrent state.** 48 of 65 layers are SSM
   (`full_attention_interval = 4`). 6144 × 128 × 4 bytes × 48 layers plus the
   convolution state is 148.5 MiB at f32, 0.75 % from the 149.626 MiB reported.
3. **The cost is the copy, not the arithmetic.** 149.626 MiB in 116.4 ms is
   1.35 GB/s, roughly a thousand times under the card's HBM rate.
4. **The copy leaves the device.** The same buffer moves device-to-device in
   0.239 ms (655 GB/s) and device-to-host in 93.6 ms (1.68 GB/s). The card can
   do the copy in a quarter millisecond; the 116 ms is the host link, and the
   checkpoint's three sizes (149.6 / 180.7 / 202.0 MiB in 116.4 / 142.2 /
   155.2 ms) all divide by 1.35 GB/s. That is 80 % of a raw host copy. The
   independent test agrees: 21.3 MiB more checkpoint costs 29.6 ms more prompt,
   which is 1.51 GB/s if the prompt both restores and saves.
5. **The link is x4 of an x16 card.** `PCIe 2.0 x4` current: an x16 card in a
   port wired x4, so this slot cannot be widened. The endpoint's own capability
   register says Gen1 while the link trains Gen2, so the x16 projection is a
   pair: 29.2 ms at Gen2, 58.4 ms at Gen1. Either keeps prefix reuse intact.
6. **`--cache-ram 0` is not the fix.** The checkpoint is still created and still
   crosses the link; a four-token prompt costs 293 ms instead of 242 ms.
7. **`-ctxcp 0` removes it.** A four-token prompt falls from 241.7 ms to
   80.6 ms (3.0×), and a drafted tool call from 510 ms to 326 ms (1.56×; eight
   calls 4077 ms to 2550 ms, 1.60×). Acceptance and predicted tokens do not
   move, so the drafter is untouched.
8. **The flag costs prefix reuse, which is the same mechanism.** A cached
   1.1 k-token prefix costs 1103 ms instead of 245.9 ms (4.5×). Re-prefilling
   costs 0.93 ms a token, so the 161 ms the checkpoint costs buys 173 tokens of
   cached prefix. Below that, disable it; above it, keep it.

The checkpoint count is not the lever. `-ctxcp 1` still pays 245.8 ms, and
`-cms 100000` still pays 246.0 ms, because what costs 116 ms is *creating* a
checkpoint at all.

## Reproducing

    python3 measurement/served_checkpoint.py \
        --restart-cmd 'systemctl --user restart lane@ctxcp-{ctxcp}' \
        --ctxcp 32 0 1 \
        --out data/raw/served-checkpoint/raw.json \
        --tool-calls 6 --burst 8

and, for the phase table, from a journal written with `-lv 4`:

    python3 measurement/served_checkpoint.py --journal lane.log --request 0

The driver cannot change a server's flags, because how a server is launched is
not portable. Supply the command that restarts yours into the value being
measured. Then:

    python3 src/served_checkpoint.py --json tables/served_checkpoint.json

The copy probe needs a CUDA toolkit, not the model:

    nvcc -O3 -arch=sm_80 -o state_copy_probe measurement/state_copy_probe.cu
    ./state_copy_probe 150 30 96

The `--cache-ram 0` run is the same lane with that flag changed and `-lv 4`
left on. `cache-ram-0.log` holds all five `prompt eval time` lines — 805.96 ms
for the cold 43-token prompt, 292.64 and 294.04 for the two four-token warm
prompts, 1573.68 for the cold 1093-token prefill, 322.98 for the four-token
prompt on a restored 1119-token checkpoint — and every create/restore line with
its timestamp, so each window is re-derivable. The 142.2 ms and 155.2 ms
checkpoint times are the restore→create windows at 30 and 1119 tokens.
