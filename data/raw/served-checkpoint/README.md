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

`src/served_checkpoint.py` recomputes every published number from this file
without a GPU.

## Five findings

1. **The checkpoint is 116.9 ms of a 246.4 ms prompt eval.** It copies
   149.626 MiB at the position `pos_min = 38`, the same position restored
   0.02 ms earlier. On a fresh-prompt lane the server copies state it already
   has and the next request discards it.
2. **The buffer is the recurrent state.** 48 of 65 layers are SSM
   (`full_attention_interval = 4`). 6144 × 128 × 4 bytes × 48 layers plus the
   convolution state is 148.5 MiB at f32, 0.75 % from the 149.626 MiB reported.
3. **The cost is the copy, not the arithmetic.** 149.626 MiB in 116.9 ms is
   1.34 GB/s, roughly a thousand times under the card's HBM rate.
4. **`-ctxcp 0` removes it.** A four-token prompt falls from 241.7 ms to
   80.6 ms (3.0×), and a drafted tool call from 510 ms to 326 ms (1.56×; eight
   calls 4077 ms to 2550 ms, 1.60×). Acceptance and predicted tokens do not
   move, so the drafter is untouched.
5. **The flag costs prefix reuse, which is the same mechanism.** A cached
   1.1 k-token prefix costs 1103 ms instead of 245.9 ms (4.5×). Re-prefilling
   costs 0.93 ms a token, so the 161 ms the checkpoint costs buys 173 tokens of
   cached prefix. Below that, disable it; above it, keep it.

The checkpoint count is not the lever. `-ctxcp 1` still pays 245.8 ms, and
`-cms 100000` still pays 246.0 ms, because what costs 116.9 ms is *creating* a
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
