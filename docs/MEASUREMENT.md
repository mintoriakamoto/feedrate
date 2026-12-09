# Re-running the measurement

The analysis needs nothing beyond Python 3.9 and the files in this repository.
Re-measuring needs the hardware, a CUDA build of llama.cpp, and the model.

Every command below was the one actually run. Paths are variables; nothing
depends on a particular home directory.

```sh
export LLAMA_BIN=/path/to/llama.cpp/build/bin      # holds llama-bench, llama-server
export MODEL=/path/to/model.gguf
export OUT=$PWD/results                            # where jsonl lands
mkdir -p "$OUT"
export LD_LIBRARY_PATH="$LLAMA_BIN:$CUDA_LIBS"
```

## Rules that make a timing a measurement

1. **Record the GPU state with the timing.** Memory used, SM clock, memory
   clock, board power. A number without the state is not a measurement.
2. **One change, one run.** Stop the serving lane before a benchmark that needs
   the whole card. A 27.7 GB resident lane cannot coexist with a 34 GB probe.
3. **Write the file, parse the file.** Never pipe a producer into a parser that
   can fail: a `SIGPIPE` on the parser kills the producer mid-run and the four
   minutes of GPU time are lost. It happened here; it is why `-o jsonl` is used
   everywhere instead of `| python3`.
4. **Repeated launches, not one.** A single timed launch of a 21.9 µs kernel
   carries 11.8 µs of launch overhead. Median of eleven trials of twenty
   launches is the unit.
5. **Name the workload.** 246 tokens/s and 91 tokens/s are the same card. The
   prompt is the label.

## 1. The verify curve (the fit input)

One forward pass at `M` prompt rows, depth 0 and 2048, ten repetitions.

```sh
"$LLAMA_BIN/llama-bench" -m "$MODEL" -ngl 999 -sm none -fa on \
    -ctk q4_0 -ctv q4_0 -ub 2048 -t 16 \
    -p 1,2,4,9,17,33 -n 0 -d 0,2048 -r 10 -o jsonl \
    > "$OUT/verify.jsonl" 2> "$OUT/verify.err"
```

The same pass at 8192 tokens of KV, to price depth:

```sh
"$LLAMA_BIN/llama-bench" -m "$MODEL" -ngl 999 -sm none -fa on \
    -ctk q4_0 -ctv q4_0 -ub 2048 -t 16 \
    -p 9 -n 0 -d 8192 -r 10 -o jsonl \
    > "$OUT/verify_deep.jsonl" 2> "$OUT/verify_deep.err"
```

Add the dense, non-speculative decode floor:

```sh
"$LLAMA_BIN/llama-bench" -m "$MODEL" -ngl 999 -sm none -fa on \
    -ctk q4_0 -ctv q4_0 -ub 2048 -t 16 -b 1 \
    -p 0 -n 64 -d 0,2048 -r 6 -o jsonl \
    > "$OUT/dense.jsonl" 2> "$OUT/dense.err"
```

Fit it:

```sh
python3 src/cost_law.py --curve data/raw/lane-sweep7b
```

Rows 2 and 4 are held out by the code, so a change in the fit shows up as a
change in the out-of-sample error, not as a better in-sample curve.

## 2. The multi-tenant curve

`measurement/hetero_bench.sh` is the whole sweep. It varies `-npl` (sequences) and
`-npp` (prompt lengths), so the decode rows are foreign to each other while the
prefill is genuinely shared.

```sh
LLAMA_BIN=$LLAMA_BIN MODEL=$MODEL OUTDIR=$OUT/hetero ./measurement/hetero_bench.sh
```

Fit that:

```sh
python3 src/multi_tenant_fit.py --directory data/raw/hetero
```

Keep the three-row run. It is non-monotone against the four-row run and is
excluded from the fit in code, with the exclusion printed; deleting it would
hide a measurement that disagrees.

## 3. The bandwidth probe

```sh
nvcc -O3 -arch=sm_80 -o passprobe measurement/passprobe.cu
```

With the serving lane stopped and the card otherwise idle:

```sh
for gb in 8 16 24 30 34; do
  echo "===== ${gb} GB ====="
  ./passprobe "$gb" 12
done
```

Each invocation streams one buffer with one kernel, then in 651 dependent
chunks, and reports both. The difference between the one-kernel rate and the
chunked rate is the launch ramp; the difference between the chunked rate and
the lane's 639 GB/s is dequantisation, matvec and KV traffic.

## 4. The zero-weight limit (kerv)

Kerv's kernels are Triton. The harness that produced `data/raw/kerv/` is not
vendored here because it imports a kerv checkout; the method is the part that
matters and it is reproducible in ten lines:

```python
import statistics, time, torch
def timeit(fn, rep=20, trials=11):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(trials):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(rep):
            fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) / rep)
    return statistics.median(ts)
```

Warm the JIT, then time `decide_z` over a packed row buffer at three working
sets (21, 42, 84 MB). `rows_per_second = n / median_seconds`, and
`GB/s = n × 1.25 / median_seconds` for the packed encoding. The single-call
ladder in `measured.json` is the same kernel with `rep=1`, kept to show that
one timed launch understates the rate by 54 %.

```sh
python3 src/weightless_limit.py
```

## 5. Prefix reuse

Start the serving lane with a RAM prompt cache and a large context, then send
the same 3970-token prompt twice, the second time with a 245-token suffix, and
repeat that third case. Record `prompt_n`, `prompt_ms` and wall time from the
server's own metrics; do not time the client.

The lane flags that produced `data/raw/prefix/probe.log`:

```sh
"$LLAMA_BIN/llama-server" -m "$MODEL" -mm "$MMPROJ" -ngl 999 --main-gpu 0 \
    -c 262144 --spec-type draft-dflash2 -md "$DRAFTER" -ngld 999 \
    --spec-draft-n-max 8 --spec-draft-sampling probabilistic -np 1 \
    -ub 2048 -bs -fa on --jinja --metrics --slots -t 16 \
    --alias <lane-alias> --cache-ram 10240 --reasoning-effort low \
    -ctk q4_0 -ctv q4_0 -sm none --host 127.0.0.1 --port 8082
```

Readiness is `/props` returning the expected alias, not a fixed sleep. A
`503 Loading model` is a load state; a refused connection is a failure.

## 6. The per-request checkpoint

`-lv 4` makes the server log each phase with its own clock, which is the only
way to see inside `prompt_ms`. Start the lane with it, send one four-token
prompt, and read the journal:

```sh
python3 measurement/served_checkpoint.py --journal lane.log --request 0
```

The lines to expect, in order, are `restored context checkpoint`,
`init sampler`, `superseded`/`created context checkpoint`, `reserve took`, and
`prompt eval time`. The server prints a line when a phase *finishes*, so a
phase is the gap that ends at its line. Reading the gap that starts there
moves the 116.4 ms copy one phase later and reports 3 ms.

Then walk the flag, restarting the lane into each value:

```sh
python3 measurement/served_checkpoint.py \
    --restart-cmd 'systemctl --user restart lane@ctxcp-{ctxcp}' \
    --ctxcp 32 0 1 --out data/raw/served-checkpoint/raw.json \
    --tool-calls 6 --burst 8
```

Measure the same long prompt three times before concluding anything about
prefix reuse: the first sample is a cold prefill and the last is a cache hit,
so a median of the three describes neither.

## 6b. Where the copy goes

The 1.35 GB/s in the trace is the rate of a *transfer*, not of a kernel. The
same buffer moved five ways separates the two:

```sh
nvcc -O3 -arch=sm_80 -o state_copy_probe measurement/state_copy_probe.cu
./state_copy_probe 150 30 96            # device 0
./state_copy_probe 150 30 96 1          # device index 1
```

Arguments are size, iterations, pieces, and an optional device index; `150`
means the named 149.626 MiB checkpoint size. The probe prints the card it
selected, which matters when two are visible: CUDA enumerates fastest-first, so
CUDA device 0 is the CMP 170HX while `nvidia-smi` calls that card index 1. Device-to-device is 0.239 ms
(655 GB/s, stable to 0.4 % over five runs); device-to-host is 93.6 ms
(1.68 GB/s) at 150 MiB whether the host buffer is page-locked, pageable, or cut
into 96 synced pieces. Small buffers are where chunking shows — 4 MiB takes
2.52 ms pinned against 3.26 ms in 96 pieces, 29 % more (`small.out`) — so quote
the agreement at the checkpoint's size, not below it. Run it at 4, 37, 150 and 600 MiB and the host
rate stays at 1.67–1.68 GB/s with time linear in size, so neither allocation
nor call shape is the ceiling. All of it is decimal GB/s, bytes over 1e9.

The link itself:

```sh
nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
bdf=$(nvidia-smi --query-gpu=name,pci.bus_id --format=csv,noheader \
      | grep -i 'CMP 170' | cut -d, -f2 | tr -d ' ' | sed 's/^[0-9a-f]\{4\}//')
dev=/sys/bus/pci/devices/$bdf
port=$(dirname "$(readlink -f "$dev")")
for d in "$dev" "$port"; do
  echo "$(basename "$d") speed=$(cat "$d/current_link_speed") \
x$(cat "$d/current_link_width") \
max_speed=$(cat "$d/max_link_speed") \
max_width=$(cat "$d/max_link_width")"
done
```

`nvidia-smi` prints a 64-bit bus id; dropping the first four domain nibbles gives
the sysfs name, and `readlink -f` on the card's directory lands inside its
upstream port, so the second line is the port. Here that is `5.0 GT/s x4` on both,
max width 16 on the card and 4 on the port, and max speed 2.5 GT/s on the card
against 16.0 GT/s on the port.

Read that carefully, because the two ceilings have different owners. The port is
wired for four lanes, so width is the slot's limit. The port advertises 16 GT/s,
so generation is not the port's limit either — the card is. The card's own
`max_link_speed` says 2.5 GT/s and `nvidia-smi` says `Device Max 1`, while the
link actually trains at 5.0 GT/s, so that register is unreliable. A Gen1 x4 link
cannot carry the measured 1.68 GB/s, so the trained figure is the trustworthy one
and the x16 projection is quoted both ways. The only hardware lever is a x16
slot. The `-c 524288` pool probe and the
`--cache-ram 0` run use the same lane with one flag changed; their logs are
`pool-524288.log` and `cache-ram-0.log`.

Here that prints Gen2 x4 current, the card's own maximum x16, and the port's
maximum x4: an x16 card in a slot wired for four lanes, so this slot cannot be
widened. Read `max_link_speed` too, because it disagrees: the endpoint advertises
2.5 GT/s (Gen1) while the link trains at 5.0 GT/s (Gen2), and `nvidia-smi`
reports `Device Max 1` beside `Max 2`. A Gen1 x4 link cannot carry the measured
1.68 GB/s, so the current figure is the trustworthy one and the x16 projection
is quoted both ways. The `-c 524288` pool probe and the
`--cache-ram 0` run use the same lane with one flag changed; their logs are
`pool-524288.log` and `cache-ram-0.log`.


## 7. What the analysis then checks

```sh
python3 src/reproduce.py --check     # 56 checks, every quoted number, with tolerances
python3 -m unittest discover -s tests -v
```

If a raw file changes, the checksums fail first and the contract tests fail
second. That ordering is intentional: a corrupted artifact should be caught
before it is interpreted.
