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
make test      # 44 contract tests; no GPU, no network, no dependencies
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
| `src/bench_transport.py` | the two hook mechanisms, timed on the machine that runs them |
| `src/reproduce.py` | runs all of the above, writes `tables/` |
| `tests/test_contract.py` | 44 assertions, each recomputed from `data/raw/` |
| `data/raw/` | every measurement quoted, checksummed in `data/SHA256SUMS` |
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