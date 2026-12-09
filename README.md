# Feedrate

**A measured cost law for bandwidth-bound inference, the admission controller it
implies, and its zero-weight limit.**

[![tests](https://github.com/mintoriakamoto/feedrate/actions/workflows/ci.yml/badge.svg)](https://github.com/mintoriakamoto/feedrate/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Inference is priced per token or per FLOP. On a single accelerator this machine
prices forward passes: a fixed read of the model's immutable weights, plus a
linear and a quadratic term in the rows that ride along.

```
T(M) = 26.578 + 0.3848·M + 0.0260758·M²   ms        M* = 31.93 rows
```

The fixed term is 16.994 GB of weights divided by 639 GB/s, so it is paid
whether the pass carries one row or thirty-three. The marginal row at nine rows
costs 0.85 ms against a 26.58 ms pass. Everything else in this repository
follows from that ratio.

Read the paper: **[PAPER.md](PAPER.md)**.

## Quick start

```sh
git clone https://github.com/mintoriakamoto/feedrate.git
cd feedrate
make test      # 75 contract tests; no GPU, no network, no dependencies
make tables    # regenerate every number the paper quotes
make check     # exit 1 if any quoted number moved
```

Python 3.9+ and nothing else. No pip install, no virtualenv, no CUDA, no model
download. The raw measurements ship in `data/raw/`, so the whole paper is
auditable on a laptop.

## Install into every agent harness

One command, after the clone:

```sh
./install.sh
```

It detects the harness skill directories that exist and links this artifact into
each of them. Nothing is copied, so there is exactly one checkout and one
version of the truth.

```
~/.agents/skills/feedrate          ->  <clone>/skill/feedrate
~/.claude/skills/feedrate          ->  <clone>/skill/feedrate
~/.config/opencode/skills/feedrate ->  <clone>/skill/feedrate
~/.hermes/skills/feedrate          ->  <clone>/skill/feedrate
~/.pi/skills/feedrate              ->  <clone>/skill/feedrate
~/.local/bin/feedrate                   ->  <clone>/bin/feedrate
```

| harness | how it picks the skill up |
|---|---|
| OpenCode | scans `~/.config/opencode/skills/*/SKILL.md` |
| Claude Code | scans `~/.claude/skills/*/SKILL.md` |
| Codex / `.agents` consumers | scans `~/.agents/skills/*/SKILL.md` |
| Hermes | scans `~/.hermes/skills/*/SKILL.md` |
| pi | scans `~/.pi/skills/*/SKILL.md` |

Because every link points into the clone, the update story is one command:

```sh
git -C <clone> pull     # paper, numbers and every harness at once
```

If a harness moves or you add one, `./install.sh --root DIR` adds a root, or
`FEEDRATE_SKILL_ROOTS=dir:dir ./install.sh` re-targets at install time.
`./install.sh --list` shows every path it would touch without writing anything,
`--dry-run` prints the exact commands, and `./install.sh --uninstall` removes
only the links that point into this checkout. A real directory already sitting
at the target is never deleted unless you pass `--force`.

The command-line surface is the same for every harness:

```sh
feedrate where        # the checkout this resolves to
feedrate law          # refit the cost law from data/raw
feedrate admission    # the controller and its scenarios
feedrate kerv         # the zero-weight limit and the pass bridge
feedrate tools        # price a tool-call workload: generation, decision, transport
feedrate transport    # time in-process dispatch against a subprocess spawn
feedrate served       # the law against a live lane's own timings
feedrate placement    # which placement wins, and the charge none removed
feedrate checkpoint   # the charge named: a recurrent-state copy over a x4 link
feedrate check        # every quoted number, with tolerances
feedrate test         # the contract suite
```

## What is in here

| path | what it is |
|---|---|
| `PAPER.md` | the paper, twelve sections, every number traceable to a file |
| `src/cost_law.py` | fit of `T(M) = W + aM + bM²`, with rows 2 and 4 held out |
| `src/multi_tenant_fit.py` | the same law when the rows belong to different requests |
| `src/admission.py` | the boundary, the greedy controller, 13 self-tests |
| `src/weightless_limit.py` | a kernel with no shared weights, and the bridge back |
| `src/tool_pricing.py` | a tool-call workload priced as generation, decision and transport |
| `src/served_lane.py` | the law against a live API's own timings, and the slot count |
| `src/served_placement.py` | which placement wins, and the fixed charge none of them removed |
| `src/served_checkpoint.py` | the charge named: a recurrent-state copy over the host link, and `-ctxcp 0` |
| `src/bench_transport.py` | the two hook mechanisms, timed on the machine that runs them |
| `src/reproduce.py` | runs all of the above, writes `tables/` |
| `tests/test_contract.py` | 75 tests over `data/raw/`; the live-hardware ones pin what the probe recorded, and one enforces the PRIVACY.md claims |
| `data/raw/` | every measurement quoted, checksummed in `data/SHA256SUMS` |
| `data/raw/served-lane/` | concurrency, per-request split and prefill curve from a live lane |
| `data/raw/served-placement/` | placement matrix, per-call latency, prefix and tool-call rows |
| `data/raw/served-checkpoint/` | the per-phase trace, the state arithmetic, the `-ctxcp` sweep, the five-way copy probe and the link |
| `measurement/` | the benchmark driver and the bandwidth probe, to re-measure |
| `docs/MEASUREMENT.md` | exact invocations, GPU state, and the failure modes |
| `docs/PROVENANCE.md` | where each artifact came from, and what was redacted |

## The five results

**1. The law, validated out of sample.** Rows 1, 9, 17, 33 are fitted; rows 2
and 4 are predicted at −4.7 % and +13.5 %. Depth barely matters: at 8192 tokens
of KV the nine-row pass is 5.6 % slower than at depth 0, so KV is not the
dominant term on this machine.

**2. Where the bandwidth goes.** The card reads at 1482 GB/s with one kernel.
At the model's real 26 MB chunk size it is 1130 GB/s. The real decode step is
639 GB/s. So the fixed pass is 57 % memory and 43 % compute, and the compute
half is the larger recoverable piece.

**3. Two regimes, not one.** A second binary (`llama-batched-bench`) reproduces
the fixed cost, 4.0 % apart, and shows the row price tripling when rows come from
different sequences. The single-sequence law overstates multi-tenant throughput
by 22.9 %, 55.1 % and 85.9 % at 8, 16 and 32 rows. An earlier 167 t/s prediction
is withdrawn; the corrected figure is 91.1 t/s against 105.5 t/s measured.

**4. The zero-weight limit.** Delete the fixed term and the law becomes
`rate = feed / bytes-per-decision`. Measured on the same card, kerv's kernels
reach 956 GB/s, 65 % of the read ceiling. One language pass equals 2.033 × 10¹⁰
such decisions, and 8 × 10¹² decisions/s is 10.5 cards — arithmetic, not a
demonstration.

**5. What a tool call costs.** Eight independent calls priced as generation,
decision and transport: 658.7 ms batched against 2856.1 ms serial, of which the
model writing the calls is 84.9 %, the decision is 1.6 × 10⁻⁹ %, and the hook
crossings are 15.1 %. Move the hook in-process and generation becomes 100.00 % —
the decision is ten thousand times cheaper than the work it gates, and a
historic ~83,000× hook headline reduces to 9,434× on its own two numbers.

## Does it work on a live lane

The five results above come from benchmark binaries. One lane of the same card
was measured through its API, and the answer splits in three:

| what | the paper says | the lane does |
|---|---:|---:|
| decode, one stream | 37 tok/s | **150 tok/s** |
| a pass at ~7.7 rows | 31.1 ms | **28.5 ms** |
| eight concurrent requests | 4.34× cheaper | **1.01×** |
| prefill, 22 000 tokens | not priced | **933 tok/s** |
| eight 30-token tool calls | 2856 ms | **6186 ms** |

The law predicts a real served pass to 7–9 %, high side, through a different
binary running a drafter on rows it was never fitted on. The drafter is why one
stream reaches 150 tok/s: it fills each pass with ~7.7 rows of work.

The batching gain did not arrive on that capture, because the lane was started
with **one slot**. Eight concurrent requests queue: the slowest takes 8.0× the fastest, and
concurrency measures 1.01×. The lever exists; it is a server flag away, and it
costs context per slot. With the drafter already loading each pass, the law puts
the best split at four slots and 1.82× — not 4.34×.

And a real call pays a prompt tax the three-term price has no term for: 293 ms
even when four new tokens are all that changed, 495 ms for 29 new tokens. That
is why eight real calls cost 6186 ms against 2856 ms of serial prediction.

**The tax is a context checkpoint.** The server's `-lv 4` trace prices one
four-token request phase by phase: 116.4 ms of the 246.4 ms prompt eval is a
single copy of the model's recurrent state, 149.626 MiB, created at the exact
position it was restored from one millisecond earlier. 48 of 65 layers are SSM,
and 6144 × 128 × 4 bytes × 48 plus conv state is 148.5 MiB, 0.75 % from the
reported size.

**The copy leaves the device.** The same buffer moved by a probe on the same
card, with the model resident: device-to-device **0.239 ms** (655 GB/s),
device-to-host **93.6 ms** (1.68 GB/s), flat from 4 MiB to 600 MiB. The
checkpoint's three measured sizes divide by one rate — 149.6 MiB in 116.4 ms,
180.7 in 142.2, 202.0 in 155.2, all **1.35 GB/s**, which is 80 % of a raw copy
and 1.24× it once restore and bookkeeping are counted. Growing the checkpoint
by 21.3 MiB adds 29.6 ms to the same prompt: **1.51 GB/s**, the link again.
So the charge buys host-link bytes, not compute. The link is PCIe 2.0 x4 — an
x16 card in a port wired x4, so this slot cannot be widened. A x16 Gen2 slot
would make the charge 29.2 ms, a Gen1 x16 58.4 ms. `--cache-ram 0` does not
move the checkpoint in-device; it keeps the checkpoint and loses the prompt
cache.

`-ctxcp 0` removes it:

| | checkpoints on | `-ctxcp 0` |
|---|---:|---:|
| prompt eval, 4-token prompt | 241.7 ms | **80.6 ms** |
| prompt eval, 1.1 k-token prefix cached | 245.9 ms | 1103.1 ms |
| one drafted tool call | 510 ms | **326 ms** |
| eight drafted tool calls | 4077 ms | **2550 ms** |

1.56× per call and 1.60× across eight, with acceptance and predicted tokens
unchanged. The price is prefix reuse: the checkpoint *is* the prefix cache for
a hybrid SSM model, and re-prefilling costs 0.93 ms a token, so the 161 ms the
checkpoint costs buys 173 tokens of cached prefix. Below that crossover,
disable it; above it, keep it and pay the 161 ms.

Reproduce that from the capture:

```sh
python3 src/served_checkpoint.py
```

Reproduce it from the captures, no GPU needed:

```sh
python3 src/served_lane.py
```

## Verify, do not trust

Every number in the paper is emitted by a script from a file in `data/raw/`:

```sh
python3 src/reproduce.py            # prints the table, writes tables/*.json
cat tables/PAPER-NUMBERS.md         # value, unit, script, raw source
python3 src/reproduce.py --check    # PASS/FAIL per quoted number
```

`data/SHA256SUMS` pins the raw bytes. If a measurement is edited, the checksum
test fails before the fit can move.

## Use it as a library

The CLI is a wrapper. The modules are plain Python with no third-party imports,
so a planner or a harness can price a step directly:

```python
import sys
sys.path.insert(0, "<clone>/src")

import cost_law, tool_pricing

rows = cost_law.load_benchmark_rows("<clone>/data/raw/lane-sweep7b")
law, fit, held = cost_law.fit_cost_law(rows)
law.step_ms(9)        # 32.15  predicted ms for a nine-row pass
law.marginal_ms(9)    #  0.854 ms for the ninth row
law.phase_boundary_rows()   # 31.93

tool_pricing.price_workload(calls=8)["totals"]
# {'batched_ms': 658.65, 'serial_ms': 2856.07, 'gain': 4.34, ...}
```

`law.step_ms(rows)` answers "how long is this pass". `law.marginal_ms(rows)`
answers "what does one more row cost". `law.phase_boundary_rows()` is where the
second term overtakes the first. Those three calls are the whole model.

## Hardware and data

One workstation: AMD Ryzen 9 9950X, one NVIDIA CMP 170HX (GA100, 74 SMs,
40 MiB L2, 40 GiB HBM2e, 1.56 TB/s specification), one 27.3 B-parameter
Qwen-family checkpoint at 4.98 bits per parameter across the file. Serving build llama.cpp
b12818. Details in [docs/PROVENANCE.md](docs/PROVENANCE.md).

The measurement was taken with the serving lane stopped; `docs/MEASUREMENT.md`
records the flags, the readiness check, and the GPU state that must accompany a
timing.

## Limits

One card, one model, one prompt distribution, rows 1–33. The law's form should
transfer; the coefficients will not. A model that fits in L2 has no pass to
price. Read §10 of the paper before quoting a number from it.

## Privacy and security

No telemetry, no network calls, no third-party dependencies. Two host paths in
the raw benchmark JSON were replaced with placeholders before publication; the
numbers were not touched. [PRIVACY.md](PRIVACY.md) lists exactly what is and is
not in the tree. [SECURITY.md](SECURITY.md) states the attack surface and how to
report a problem.

## Cite

```bibtex
@misc{mintoriakamoto2026feedrate,
  title  = {Feedrate: a measured cost law for bandwidth-bound inference},
  author = {mintoriakamoto},
  year   = {2026},
  note   = {Preprint and artifact, https://github.com/mintoriakamoto/feedrate}
}
```

Or use [CITATION.cff](CITATION.cff).

## License

MIT. See [LICENSE](LICENSE).