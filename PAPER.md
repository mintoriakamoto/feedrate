# Feedrate: a measured cost law for bandwidth-bound inference, its admission controller, and its zero-weight limit

**mintoriakamoto** · 8 December 2026 · preprint · code and data: this repository

---

## Abstract

Inference serving is usually priced in tokens or in FLOPs. Neither is the unit
this machine sells. Measuring one forward pass at a controlled number of
verified rows on a single 40 GiB accelerator, the cost is not proportional to
work at all: it is a fixed read of the model's immutable state plus a linear and
a quadratic term,

    T(M) = 26.578 + 0.3848·M + 0.0260758·M²   ms,

where the fixed term is 16.994 GB of weights divided by 639 GB/s. Two row
counts held out of the fit are predicted to −4.7 % and +13.5 %, so the form is
falsifiable rather than a curve drawn through its own data. The fixed term is
57 % memory and 43 % compute: the card reads at 1482 GB/s, a read of the same
bytes at the model's real chunk size runs at 1130 GB/s, and dequantisation,
multiply-add and KV traffic take the rest.

Because the fixed term is paid whether a pass carries one row or thirty-three,
the marginal price of a row at nine rows is 0.85 ms against a 26.58 ms pass, a
31 : 1 ratio. That ratio yields a phase boundary at 31.9 rows and an admission
policy that measures 1.85× on four turns from one sequence. A second, independent
binary reproduces the fixed term, 4.0 % apart, and shows the policy breaks when
rows belong to different sequences: the row price triples, the boundary falls to
21.9, and the single-sequence law overstates multi-tenant throughput by 23 %, 55 %
and 86 % at 8, 16 and 32 rows.

The law has a limit worth stating separately. A decision kernel with no shared
weights pays no fixed term at all, so its rate is pure feed. Measured on the same
card, it reaches 956 GB/s, 65 % of the read ceiling, where the language lane
reaches 43 %. One language pass is therefore 2.03 × 10¹⁰ such decisions, and a
claim of 8 × 10¹² decisions per second is 10.5 cards — arithmetic, not a
demonstration.

---

## 1. The unit of account

Three units are candidates for "one unit of inference".

**A FLOP** is the roofline's unit [1]. It is the right unit for a kernel that is
compute-bound, and the wrong one for a decoder that spends its time waiting on
memory: at one row, 43 % of this machine's forward pass is memory and 43 % is
arithmetic, and the split moves with the flags.

**A token** is the unit operators buy. It is not a unit of work. On this
machine the same token costs 27.08 ms when it is alone and 2.05 ms when it rides
a 33-row pass, a 13× spread. A price per token is therefore a price per
*situation*, and two vendors quoting tokens per second are quoting two different
situations.

**A pass** — one full read of the model's immutable state, carrying whatever
rows are admitted — is the unit that stays fixed. The weights do not change
between requests. The card re-reads them every step regardless of how many rows
the step carries. Everything the scheduler can control is rows per pass, and the
price of a row is a derivative of the pass, not a property of the token.

This paper measures that law, derives the policy it implies, finds the two
places it changes shape, and then deletes its fixed term to see what the same
arithmetic says about a machine with no shared weights at all.

**Relation to prior work.** Speculative decoding [2, 3] is what makes a pass
carry more than one row, and its acceptance curve is an input to the policy in
§5. Continuous batching [4] and paged attention [5] are the mechanisms that let
rows from different requests share a pass; §6 measures the price of doing so.
Roofline [1] and the inference-scaling analysis of Pope et al. [6] supply the
bandwidth argument; §4 measures it rather than modelling it. The contribution
here is not a new kernel. It is the cost function, its validity domain, and the
correction that appears when the rows are not all yours.

---

## 2. Method

One machine: AMD Ryzen 9 9950X, one NVIDIA CMP 170HX (GA100, 74 SMs, compute
capability 8.0, 40 MiB L2, 40 960 MiB HBM2e, 1410 MHz SM clock, 250 W cap,
1.56 TB/s specification). One model: a 27.3 B-parameter Qwen-family checkpoint,
4.98 bits per parameter across the file (16 994 361 344 bytes over 27 320 697 856
parameters; the Q4_K_M tensor format is nominally 4.85 bpw), 770 tensors, q4_0 KV
cache, 262 144-token context. The model is resident for every measurement.

Four measurement paths, chosen so that no claim rests on one binary:

| path | binary | what it isolates |
|---|---|---|
| verify curve | `llama-bench`, one forward, `-r 10` | cost of a pass carrying M rows of one sequence |
| bandwidth probe | a 60-line CUDA reader, `-arch=sm_80` | the card's ceiling and the shape penalty |
| multi-tenant curve | `llama-batched-bench`, `-npl` sequences | rows from different sequences in one batched forward |
| decision kernels | kerv's Triton kernels, unmodified | the same feed question with no shared state |

Every number in this paper is a median or a fit over those files, and every file
travels with the repository under `data/raw/`. `src/reproduce.py` regenerates
the whole table set and `tests/test_contract.py` fails if a quoted number moves.

Two practices matter for reading the results. First, every timing is paired with
the GPU state: residency in MiB, SM clock, memory clock, board power. A number
without the state is not a measurement. Second, a single timed launch is not a
rate; §9 shows a one-call measurement understating the same kernel by 54 %.

---

## 3. The law

`llama-bench` runs one forward pass and reports tokens per second, so the cost
of the pass is `rows / tokens_per_second`. Sweeping rows and fitting

    T(M) = W + a·M + b·M²

over rows 1, 9, 17 and 33 at depth 0 gives

| term | value | interpretation |
|---|---:|---|
| `W` | **26.5776 ms** | one read of 16 994 361 344 B at 639 GB/s |
| `a` | **0.384762 ms/row** | KV plus the linear parts of the forward |
| `b` | **0.0260758 ms/row²** | attention, which grows with rows per row |
| `M*` | **31.93 rows** | where `b·M² = W` |

Rows 2 and 4 were measured and **excluded from the fit**. The law has to predict
them:

| rows | depth | measured ms | law ms | error |
|---:|---:|---:|---:|---:|
| 1 | 0 | 27.08 | 26.99 | −0.3 % |
| **2** | **0** | **28.80** | **27.45** | **−4.7 %** (held out) |
| **4** | **0** | **25.14** | **28.53** | **+13.5 %** (held out) |
| 9 | 0 | 31.91 | 32.15 | +0.8 % |
| 17 | 0 | 40.84 | 40.65 | −0.5 % |
| 33 | 0 | 67.64 | 67.67 | +0.0 % |
| 9 | 2048 | 32.22 | 32.15 | −0.2 % |
| 9 | 8192 | 33.71 | 32.15 | −4.6 % |

Three things follow from the table.

**The fixed cost is a weight read, not a fitted intercept.** 16 994 361 344 B in
26.5776 ms is 639.4 GB/s, and the byte count is an independent measurement (the
GGUF tensor table), not a parameter. The quadratic form is therefore forced: a
model that reads the same bytes at any batch size has a constant term.

**Depth barely matters.** At 8192 tokens of KV the nine-row pass costs 33.71 ms
against 31.91 at depth 0, +5.6 %. KV traffic is inside `a`, and `a` is small. A
model that priced KV as the dominant term would be wrong on this machine.

**The law is an envelope, not a pointwise fit.** The +13.5 % error at the
held-out four-row point is a real defect, not rounding: the four-row pass came in
*faster* than the one-row pass, because four rows amortise the launch tail better
at that shape. The law is monotone and the measurement is not. Every derived
quantity in §5 is computed from the fitted form, so a step that lands in that
dip is priced above its measurement. This is stated rather than smoothed away.

---

## 4. Where the 639 GB/s goes

The card is specified at 1560 GB/s. The lane achieves 639. The question is
whether 639 is the card or the program. A 60-line reader that streams one buffer
through one kernel, swept from 8 GB to 34 GB with the serving lane stopped, gives
two facts.

**The read ceiling is flat at ~1480 GB/s from 8 GB to 34 GB.** There is no
capacity penalty: filling 34 of 40 GiB costs 0.5 % of bandwidth. The whole model
plus the KV cache can stay resident without slowing the pass, which is the
precondition for any pass-priced cost model.

**Chunked reads climb with chunk size.** 651 dependent kernels over the same
buffer give 926.9 GB/s at 8 GB (12.29 MB chunks) and 1285.3 GB/s at 34 GB
(52.23 MB chunks). It is a per-launch ramp cost amortised over the chunk, not a
fixed tax. At the model's real shape — 16.994 GB in 651 chunks of 26.1 MB — the
interpolated pure-read rate is **~1130 GB/s**.

The decomposition of `W` follows.

| stage | GB/s | loss | cause |
|---|---:|---:|---|
| one kernel, any size | ~1480 | — | the card |
| at the model's 26 MB chunk size | ~1130 | −24 % | 651 launch ramps |
| the real decode step | 639 | −43 % | dequant + FMA + KV + graph breaks |

| term | ms | share of `W` |
|---|---:|---:|
| bytes at the card's ceiling | 11.48 | 43 % |
| kernel granularity | 3.56 | 13 % |
| dequant + matvec + KV | 11.54 | 43 % |

So the pass is **57 % memory and 43 % compute**, and the compute half is the
larger of the two recoverable pieces. That is an uncomfortable result for the
usual framing: on this machine, at this quantisation, the weight read is no
longer the dominant inefficiency. Fusing the matvec into the read is the only
way to collect both halves, and it does not exist in this build. Disabling CUDA
graphs or fusion both made the step slower, which says the runtime already holds
the cheap half.

The honest headroom, if each deficit were removed independently:

| intervention | `W` | step at 9 rows | tokens/s at 2.740 tok/step |
|---|---:|---:|---:|
| today | 26.58 ms | 31.9 ms | 86 |
| granularity only (1.31×) | 20.3 ms | 25.6 ms | 107 |
| compute-in-read only (1.77×) | 15.0 ms | 20.3 ms | 135 |
| both | 11.5 ms | 16.8 ms | 163 |

The last row assumes the two deficits are independent, which they are not. It is
an upper bound on a kernel that does not exist.

---

## 5. The policy the law implies

Differentiate the law:

    dT/dM = a + 2b·M

At nine rows that is 0.854 ms. A fresh pass is 26.58 ms. The ratio is **31.1
rows for the price of one**, and it is the entire design space.

The boundary `M* = sqrt(W/b) = 31.93` is where the attention term equals the
fixed pass. Below it, an extra row costs less than the pass it rides in. Above
it, the pass is attention-priced and the scheduler should open a second pass
instead of widening the first.

The controller is greedy in value density with one asymmetry: **generation is
latency-critical and classify is best-effort**. Generation items enter first, in
descending useful-token-per-row order; classify rows fill the remaining capacity
of the same pass. A classify row cannot extend a pass by a full `W`, so admitting
one is nearly free, and a generation request cannot be dropped in favour of one.

Useful tokens for a generation item are an expectation, not a row count. With
`rows = n_draft + 1`, the first token is the argmax and is always produced; each
draft row is accepted with a depth-dependent probability. The measured curve is
front-loaded — 0.874, 0.722, 0.588, 0.482, 0.398 accepts per draft at depths
0–4 — so a flat `p^d` model understates it. The curve in
`data/raw/cache/draft-curve.json` integrates to **2.740 tokens per 8-row pass**
on agent prose (993 drafted, 254 accepted, 400 tokens over 146 steps).

Three scenarios, computed by `src/admission.py` from the measured constants:

| scenario | admitted | rows | step | useful | rate | gain |
|---|---:|---:|---:|---:|---:|---:|
| 4 turns, one sequence | 3 / 4 | 24 | 50.83 ms | 8.22 | 161.7 t/s | 1.85× |
| 1 turn + 24 classify rows | 24 / 25 | 31 | 63.56 ms | 25.74 | 404.9 t/s | 10.26× |
| 4 turns, 16 rows each | 1 / 4 | 16 | 39.41 ms | 2.92 | 74.1 t/s | 1.00× |

The third row is the negative control. Sixteen rows per item exceed the boundary,
so the controller admits one and defers three. It does not silently widen the
pass and it does not report a gain it cannot pay for.

**On hardware, batching is real but speculation eats the gain.** Four diverse
requests on the serving lane, dense, go from 39.0 t/s serial to 119.1 t/s
concurrent, **3.05×**, at a 1.24× latency cost. The same four requests on the
speculative path go from 101.0 to 105.5 t/s, **1.04×**, at a 2.95× latency cost.
The speculative path already spends the batch's headroom on draft rows, so a
second tenant buys almost nothing. A scheduler that prices passes without
knowing whether the lane is speculative will over-promise by roughly 3×.

---

## 6. The same pass, a different row price

The law above was fitted on rows from **one** sequence's draft chain. A serving
system batches rows from **different** requests. Whether those cost the same is
an empirical question, and `llama-batched-bench` answers it in a binary that
shares no code path with the verify curve.

The shape matters: `-npp 32,64,128,256 -npl 4` builds 480 prompt rows in one
prefill forward (480 ≤ the 512-row micro-batch) and then advances four rows per
decode step. The prefill is genuinely shared, and the decode rows are genuinely
foreign to each other.

| rows | measured ms/step | multi law | error | single law | error |
|---:|---:|---:|---:|---:|---:|
| 1 | 26.66 | 26.88 | +0.8 % | 26.99 | +1.2 % |
| 2 | 30.28 | 28.36 | −6.3 % | 27.45 | −9.3 % |
| 4 | 30.06 | 31.62 | +5.2 % | 28.53 | −5.1 % |
| 8 | 38.51 | 39.44 | +2.4 % | 31.32 | **−18.7 %** |
| 16 | 61.13 | 60.17 | −1.6 % | 39.41 | **−35.5 %** |
| 32 | 121.91 | 122.07 | +0.1 % | 65.59 | **−46.2 %** |

Refitting gives

    T(M) = 25.5126 + 1.31465·M + 0.0532139·M²   ms,   M* = 21.90 rows

with a worst error of 6.3 % over the six row counts used. The three-row run is
excluded and reported: 37.6 ms at three rows against 30.1 ms at four is not
monotone, so it cannot be a pass of the same shape. The exclusion is a decision
about which measurement is a measurement, and it is stated rather than applied
silently.

Two results are worth separating.

**The fixed term is a machine property.** 25.51 ms here against 26.58 ms in the
verify curve: two binaries, different batching logic, 4 % apart. `W` is the
weight read, and it does not care who wrote the code.

**The row price is a tenancy property.** The linear coefficient is 3.4× larger
for foreign rows and the quadratic term doubles. A foreign row cannot ride the
generator's draft chain: it has its own KV, its own positions and its own
logits, so it costs full attention. The consequence is that the single-sequence
law overstates multi-tenant throughput by **22.9 %, 55.1 % and 85.9 %** at 8, 16
and 32 rows, and the boundary falls from 31.9 to 21.9 rows.

That error is large enough to withdraw a number. An earlier report of this work
predicted 167 tokens/s for four speculative 8-row turns from the single-sequence
law. At the measured multi-tenant price the same case is **91.1 t/s**, and the
serving lane measures **105.5 t/s** on its own speculative `-np 4` path. The
prediction was not only wrong, it was wrong in the optimistic direction, and the
corrected figure is conservative by 15 % against hardware. Both stand in the
record; the 167 does not.

---

## 7. An agent turn pays only its delta

A chat turn re-sends the whole conversation. If the pass were priced per prompt
token, the cost of a long conversation would grow quadratically in turns. It
does not, because the prefix is cacheable.

A 3970-token prompt, sent four times to the serving lane:

| case | prompt tokens processed | prompt ms | wall | cached |
|---|---:|---:|---:|---:|
| cold, cache off | **3970** | 4390.3 | 4.396 s | 0 |
| same prompt, cache on | **4** | 342.8 | 0.345 s | 3966 |
| prompt + 245-token suffix | **245** | 636.2 | 0.639 s | 3970 |
| repeat of the third | **4** | 344.3 | 0.347 s | 4211 |

A repeated 3970-token prefix is processed as four tokens. Wall time falls 12.81×,
and appending 245 new tokens costs 245 tokens of prefill rather than 4215. The
floor is visible in the table: the 342.8 ms a "free" repeat still costs is KV
restore, not compute.

This is what makes the pass law compatible with agent traffic. The unit of
purchase is not the conversation; it is the delta, plus a pass per step.

---

## 8. The zero-weight limit

Delete `W` and the law says something testable about a different machine. Kerv
is a decision engine in this tree: given a row of features it returns approve,
deny or escalate in a handful of floating-point operations. Its parameters are
three scalars in registers. It streams no shared weights, so it pays no fixed
term, and its rate is exactly

    rate = feed / bytes-per-decision

Measured on the same card, kernels unmodified, medians of eleven trials of
twenty launches:

| kernel | encoding | rows/s | GB/s | % of the 1482 GB/s ceiling |
|---|---|---:|---:|---:|
| `decide_z`, 21 MB (L2) | 1.25 B | **764.9 × 10⁹** | **956.1** | 65 % |
| `decide_z`, 42 MB | 1.25 B | 633.0 × 10⁹ | 791.3 | 53 % |
| `decide_z`, 84 MB (past L2) | 1.25 B | 661.8 × 10⁹ | 827.3 | 56 % |
| `decide_2bit`, 38 MB | 2.25 B | 287.3 × 10⁹ | 646.4 | 44 % |
| `decide_multi`, M = 16 | 1.25 B | 156.3 × 10⁹ rows = **2344.1 × 10⁹ answers** | — | — |

The 21 MB working set fits in the 40 MiB L2, which is why it leads. Past L2 the
rate settles at 662 × 10⁹, and the 42 MB point that dips below it is a
transition, not a ceiling.

A one-call-at-a-time measurement of the same kernel at the same size reports
496.9 × 10⁹ rows/s, 54 % slower, because 11.8 µs of launch sits on a 21.9 µs
kernel. Kerv's own harness amortises, so its numbers are sound; a kerv figure
lifted from a one-shot notebook cell is not.

**Pricing a claim.** A rate of 8 × 10¹² decisions/s at 1.25 B per decision is a
feed of 10 TB/s. Against measured silicon:

| reading of "decision" | per card | cards for 8 × 10¹²/s |
|---|---:|---:|
| z-space rows, L2 resident | 764.9 × 10⁹ | **10.5** |
| z-space rows, past L2 | 661.8 × 10⁹ | 12.1 |
| 2-bit feature rows | 287.3 × 10⁹ | 27.8 |
| M = 16 threshold answers | 2344.1 × 10⁹ | **3.4** |
| per day rather than per second | — | 1 card, 10.5 s |

Only the last two readings avoid a double-digit fleet, and both need a caveat.
The M = 16 reading counts sixteen threshold cuts per row as sixteen decisions,
which costs 4.9× the per-row time of `decide_z` (0.107 ms against 0.022 ms); it
is a legitimate reading of the kernel, not a free multiplier. The per-day reading
is a unit correction, not a throughput result. A fleet number also assumes each
card carries 0.95 TB/s, which is 65 % of this card's ceiling and four times what
the shipped kernel extracts from an RTX 4050 — the arithmetic requirement is not
a demonstration.

**The bridge to §3.** One weight pass is 26.5776 ms. At 764.9 × 10⁹ rows/s that
is **2.033 × 10¹⁰ kerv decisions**, so 8 × 10¹²/s is **393.5 weight-pass
equivalents per second**. Cross-check: 10.46 cards × 37.6 passes/s = 393.6. The
two laws describe one machine, and the identity closes to 0.02 %.

The ratio of the two feeds is the price of being a language model: 956 GB/s for
a kernel with no shared state against 639 GB/s for one that dequantises, matvecs
and maintains a KV cache. That 1.50× is the whole difference, and it is the
measured content of "the fixed term is 43 % compute".

---

## 9. What a tool call costs

An agent that calls tools is paying three different machines, and a single
multiplier for "faster tool calls" is a claim that has not named which one it
moved.

| term | what it is | where it is measured |
|---|---|---|
| generation | the model writes the call: a fixed weight read per pass plus marginal rows | §3 and §5 |
| decision | whether the call is allowed: one feature row through a kernel with no shared weights | §8 |
| transport | how the hook crosses from the harness to the decision | this section |

The generation term is the pass law with the acceptance curve applied to call
output. The decision term is eight rows at 764.9 × 10⁹ rows/s. The transport
term is a per-call crossing, measured here by timing two mechanisms on the
machine that serves the lane.

Eight independent tool calls, thirty tokens each, eight draft rows per call,
single-sequence regime:

| term | batched | serial | share of batched |
|---|---:|---:|---:|
| generation | **559.147 ms** | 2756.560 ms | 84.89 % |
| decision | 1.05 × 10⁻⁸ ms | 1.05 × 10⁻⁸ ms | 1.6 × 10⁻⁹ % |
| transport, subprocess | 99.505 ms | 99.505 ms | 15.11 % |
| total | **658.652 ms** | 2856.065 ms | — |

Batching the generation term is 4.93×. Including the crossings it is 4.34×,
because eight subprocess hooks cost the same whether the calls are batched or
not. Move the transport in-process and the same workload is 559.147 ms: a
30.7 ns dictionary dispatch against a 12.438 ms interpreter spawn, so the
transport term falls to 245.6 ns and generation becomes 100.00 % of the cost.
The generation term does not move at all, because it is model time.

That is the whole finding, and it is the opposite of the one a hook benchmark
usually reports. The decision is ten thousand times cheaper than the model work
it gates, so paying attention to it is free; the model work is seconds, and no
hook touches it. The historic note in this tree said as much in its own list of
open gaps — "model round-trip (~seconds) = dominant tool-call latency; kerv
cannot touch it" — while the headline above that list read ~83,000×.

**That headline does not survive its own table.** The row gives ~50 ms before
and 5.3 µs after, which is 9,434×. The 83,019× figure is 440 ms divided by
5.3 µs, so the multiplier implies a baseline 8.8× larger than the baseline
printed beside it. A multiplier that disagrees with the two numbers it is
derived from is not a measurement of anything. Replaced by the benchmark above,
the honest statement is a ratio between two measured crossings, with the
workload's generation time sitting outside it.

Price a tool call, then, by pricing a pass: calls per pass, passes per call,
step time at the resulting row count. Everything else is rounding.

---

### Checked against a live lane

Every number above comes from the model. One lane on the same card reports what
a client actually receives: one slot with all 262 144 tokens of context on it,
and a dflash2 drafter capped at eight draft tokens.

| what | artifact | served lane |
|---|---:|---:|
| decode, one stream | 37 tok/s at one row | **150.2 tok/s** |
| pass at 6.4–7.7 rows | 30.1–31.1 ms | **28.1–28.5 ms** |
| eight concurrent requests | 4.34× cheaper | **1.01×** |
| prefill at 21 969 tokens | not priced | **933 tok/s** |
| one fresh 30-token call | 357 ms | **775 ms** |
| eight such calls | 2856 ms | **6186 ms** |

Three of those rows are the paper working. `llama-server` reports no pass count,
but every pass emits one base token plus the drafts it accepted, so
`passes = predicted_n − accepted`. That recovers 6.4 and 7.7 rows a pass, and
the law, fitted on `llama-bench` rows at depth 0, predicts the served pass to
**7–9 %** — high side, through a different binary, on a drafter. The drafter is
the phase boundary working from the other direction: it turns 37 tok/s into 150
by putting ~7.7 rows of useful work in each pass.

The fourth row is the paper not reaching the user. With `total_slots: 1`,
concurrent requests queue: 0.99×, 1.00×, 1.00×, 1.01× at 1, 2, 4 and 8 requests
against the same count served serially, and at 8 concurrent the slowest request
is 8.0× the fastest. The 4.34× is available only after starting the server with
more slots, which divides the same context between them, so it is a trade rather
than a free lever. With the drafter already filling a pass, the law puts the
peak at four streams — 274 tok/s, **1.82×** over one, at a quarter of the
context each. That last figure is arithmetic on the law, not a measurement; the
one slot is what blocked measuring it.

**The pool has a ceiling, and it is the header, not the card.** By bytes,
786 432 tokens of KV fit in 40 GiB. The server will not give one slot more than
the trained context. `-c 524288` at one slot loads, answers health, and then
caps the slot before it initialises: `the slot context (524288) exceeds the
training context of the model (262144) - capping`, `/props` returns 262 144, and
residency rises from 27 571 to 34 229 MiB — **6.5 GiB more on the card for no
more context**. The cap is per slot, so it binds when one slot's share would
exceed 262 144: at `-np 1` above 262 144, at `-np 2` above 524 288. Below that
the pool can grow to the 786 432 tokens the header arithmetic affords, which is
12 slots of 64 k — arithmetic on the GGUF header and the 40 GiB card, not a
run; only the capping above was measured. What it cannot do is give a single
request more than the model was trained on. The card has room; the weights do
not.

The last two rows are the paper missing a term. A served call pays prompt
processing before it emits a token, and the three-term price has no prompt term.
293 ms of prompt time for four new tokens on a cache hit, 495 ms for 29 new
tokens, and 1.2–1.4 ms of HTTP: a real call is dominated by fixed per-request
work, so eight calls cost 6186 ms against 2856 ms of serial prediction, 2.2×.
The HTTP crossing is *cheaper* than the 12.438 ms process spawn the artifact
charges, so that term is conservative. The prompt term is absent.

---

### The fixed charge has a name

The server's own per-phase trace (`-lv 4`) prices the missing term. One
four-token request, one slot, nothing else on the card:

```
restored context checkpoint (pos_min = 38, pos_max = 38, n_tokens = 39, size = 149.626 MiB)
init sampler, took 0.01 ms
superseding context checkpoint at n_tokens = 39
created context checkpoint 2 of 32 (pos_min = 38, pos_max = 38, n_tokens = 39, size = 149.626 MiB)
reserve took 3.02 ms, sched copies = 1
prompt eval time =     246.40 ms /     4 tokens
```

The server prints a line when a phase finishes, so a phase is the gap that
*ends* at its line:

| segment | ms |
|---|---:|
| request start → restore print (tokenise, schedule) | 18.4 |
| restore print → sampler print | 0.02 |
| sampler print → **created checkpoint** print | **116.4** |
| created → `sched_reserve` | 3.1 |
| reserve → `prompt eval time` (four tokens plus the first sample) | 108.0 |
| **sum** | **246.4** |

The checkpoint is created at `pos_min = 38`, the identical position that was
restored one millisecond earlier, at the identical size. On a fresh-prompt lane
the server copies 149.6 MiB, discards the copy it restored, and repeats on the
next request. The buffer is the recurrent state: 48 of 65 layers are SSM, and
6144 × 128 × 4 bytes × 48 layers plus the convolution state is **148.5 MiB at
f32** against the 149.626 MiB reported, 0.75 % apart.

**Where the 117 ms goes.** A probe on the same card, model resident, moves that
exact buffer five ways:

| path | ms | GB/s |
|---|---:|---:|
| device → device | **0.240** | 655 |
| device → page-locked host | 93.6 | 1.68 |
| device → pageable host | 94.0 | 1.67 |
| page-locked host → device | 98.6 | 1.59 |
| device → host, 96 pieces with a sync each | 94.8 | 1.66 |

GB/s here is decimal, bytes over 1e9; hinted as GiB/s the same rows read 612 and
1.56, and the two units cannot go in one ratio.

The rate does not depend on the amount: 4, 37, 149.6 and 600 MiB move at
1.67–1.68 GB/s, and 600 MiB takes 4.0× the time of 149.6 MiB. A call-shape or
allocation effect would not be flat over a 150× range.

The card copies the buffer in a quarter of a millisecond — 0.239 ms, the median
of five runs that stay within 0.4 % of each other — and the link moves it in
ninety-three. The checkpoint's three measured sizes divide by one rate and
nothing else: 149.626 MiB in 116.4 ms, 180.747 in 142.2 ms (measured with
`--cache-ram 0`) and 202.042 in 155.2 ms, all **1.35 GB/s ± 2 %**. That is 80 %
of a raw host copy, i.e. 1.24× the raw transfer once restore and bookkeeping
are added. A second, independent test agrees: raising the checkpoint by
21.3 MiB raises the same four-token prompt by 29.6 ms, which is 1.51 GB/s if
the prompt both restores and saves. The correct comparison was never HBM. It
is the host link.

That link is `PCIe 2.0 x4`: an x16 card in a port wired x4, so this slot cannot
be widened and the wire moves 1.68 GB/s. The endpoint's capability register is
unreliable — sysfs says Gen1 while the link trains at Gen2 — so the x16
projection is a pair: 29.2 ms if the link repeats Gen2, 58.4 ms if the Gen1
register is real. Either is a hardware fix that keeps every byte of prefix
reuse, where `-ctxcp 0` buys the same 161 ms by deleting the cache.

`--cache-ram 0` is not that fix. With the prompt cache disabled the checkpoint
is still created, still crosses the link, and a four-token prompt costs 292.6
and 294.0 ms instead of 241.7 — the checkpoint survives and the cache does not.

The charge is position-independent once a prefix is cached, which is the
signature of bookkeeping rather than compute. Prompt eval in milliseconds:

| prompt | `-ctxcp 32` | `-ctxcp 0` |
|---|---:|---:|
| 4 tokens, nothing cached | 241.7 | **80.6** |
| 1 100 tokens, prefix cached | 245.9 | 1103.1 |
| 1 100 tokens, prefix new | 1444.9 | 1103.2 |

`-ctxcp 0` removes the charge — 161 ms, 3.0× — leaving a floor of 80.6 ms,
which is 3.2× the benchmark's identical pass instead of 9.6×. The number of
checkpoints is not the lever (`-ctxcp 1` still pays 245.8 ms) and neither is
the spacing flag (`-cms 100000` still pays 246.0 ms): what costs 117 ms is
creating one at all.

It also removes prefix reuse, because for a hybrid SSM model the checkpoint
*is* the prefix cache — the recurrent state cannot be rolled back otherwise.
Re-prefilling costs (1103.1 − 80.6) / 1100 = 0.93 ms per token, so the 161 ms
buys 173 tokens of cached prefix. That is the crossover.

On the drafted lane an agent actually calls, the same flag is 1.56× per call:

| `-ctxcp` | per call | `prompt_ms` | `predicted_ms` | eight calls | acceptance |
|---:|---:|---:|---:|---:|---:|
| 32 (default) | 510 ms | 290.4 | 218.0 | 4077 ms | 0.512 |
| 0 (disabled) | **326 ms** | 102.9 | 218.8 | **2550 ms** | 0.512 |

`prompt_ms + predicted_ms` accounts for the wall clock to within 4 ms in both
rows, so the three-term price closes once the prompt term is named. The flag
belongs to the workload: a lane issuing fresh prompts, or prompts sharing under
~175 tokens, should disable checkpoints; a lane re-sending a growing
conversation should keep them and pay the 161 ms. The drafter and the
checkpoint are independent — acceptance and predicted tokens do not move.

---

## 10. What this does not say

**One card, one model.** Every number is one CMP 170HX and one 27.3 B
checkpoint at 4.98 bits per parameter across the file. The law's form should
transfer; the coefficients will not. A model that fits in L2 has no pass to price.

**One prompt distribution.** The acceptance curve is agent prose. On a
repetitive block the same lane measured 246 t/s and 100 % acceptance, which is a
different workload with a different curve. Throughput labels are workload
labels: 246 t/s is a repeated block, 91 t/s is diverse prose, and quoting either
without the prompt is a category error.

**A bounded row range.** The fit covers 1 to 33 rows. §6 shows it is already
wrong at 8 rows for foreign tenants, so extrapolating to 128 rows without
re-measuring is unsupported.

**A monotone assumption.** The held-out four-row point is 13.5 % off and faster
than the one-row point. Any decision that lands on that shape is mispriced.

**No multi-node result.** Nothing here says anything about tensor parallelism,
cross-device KV, or a network. The fixed term would become a collective, and
this paper did not measure one.

**Not a kernel contribution.** The 43 % compute share is a statement about this
build's dequant and matvec, not a claim that a fused kernel would collect it.

**Prefill is not priced.** The law prices one forward pass carrying M rows, which
is a decode step. Prompt processing is the same arithmetic at M in the thousands,
reaching 933 tok/s on the served lane against 150 tok/s of decode, and it is a
separate charge: a call pays a fixed per-request cost of roughly 290 ms before
its first token. Any latency claim that omits that term is wrong by the factor
measured at the end of §9. Of that charge, 117 ms is a context checkpoint, a
copy of the recurrent state that `-ctxcp 0` removes on a lane that does not
reuse prefixes. The term is therefore not one constant: it is 326 ms or 510 ms
per drafted call depending on that flag, and 81 ms or 246 ms of prompt eval on
a fresh short prompt.

**The checkpoint is a workload choice, not a tuning win.** Disabling it is 1.56×
on fresh prompts and 4.5× slower on a repeated 1.1 k-token prefix, because the
checkpoint is the prefix cache for a hybrid SSM model. A lane cannot pick one
number for both workloads, and a throughput figure quoted without the flag is
not comparable to one quoted with it.

**Batching availability is a server flag.** Everything in §5–§9 assumes rows from
different requests can occupy one pass. On the captured lane they cannot: one
slot, so concurrency measures 1.01× while the model says 4.34×. Before quoting a
batching gain, read `total_slots` — the arithmetic is not the deliverable.

---

## 11. Reproduce it

No GPU is needed to check the paper. The raw measurements are in `data/raw/` and
every derived number is recomputed from them.

```sh
git clone https://github.com/mintoriakamoto/feedrate.git
cd feedrate
make test          # 73 contract tests, no network, no GPU
make tables        # regenerates every quoted number from data/raw
make check         # fails if a quoted number moved
cat tables/PAPER-NUMBERS.md
python3 src/served_lane.py   # the law against a live lane's own timings
```

The served-lane captures in `data/raw/served-lane/` are the only numbers here
taken from an API rather than from a benchmark binary. They need no GPU to
check; re-taking them needs a lane, and `measurement/served_workload.py` is the
script that took them.

To re-run the measurement itself, `docs/MEASUREMENT.md` has the exact
`llama-bench`, `llama-batched-bench` and probe invocations, the serving-lane
flags, and the GPU state that must accompany any timing.

Two failure modes this repository was built to prevent, because both happened
during the work:

* **A producer piped into a parser that can fail.** An inline `python3 -c` with a
  quoting error closed a pipe, killed `tee`, and `SIGPIPE` killed the benchmark
  after four minutes of GPU time. Write the file, parse the file.
* **A number without its workload.** 167 t/s and 91 t/s are the same machine.
  The label is the prompt, not the hardware.

---

## 12. Artifacts

| artifact | path | what it is |
|---|---|---|
| cost law | `src/cost_law.py` | the fit, the held-out test, the throughput table |
| admission controller | `src/admission.py` | boundary, policy, 13 self-tests |
| multi-tenant fit | `src/multi_tenant_fit.py` | the second regime and its errors |
| zero-weight limit | `src/weightless_limit.py` | kerv pricing and the pass bridge |
| tool-call pricing | `src/tool_pricing.py` | generation, decision and transport for a tool workload |
| served-lane check | `src/served_lane.py` | the law against a live API's own timings, and the slot count |
| transport benchmark | `src/bench_transport.py` | in-process dispatch against subprocess spawn |
| reproduction | `src/reproduce.py` | regenerates `tables/` |
| contract tests | `tests/test_contract.py` | 73 tests tied to raw files |
| raw data | `data/raw/` | every measurement quoted, with checksums |
| served-lane captures | `data/raw/served-lane/` | concurrency, per-request split, prefill curve |
| measurement guide | `docs/MEASUREMENT.md` | how to re-run on hardware |

---

## References

[1] S. Williams, A. Waterman, D. Patterson. Roofline: an insightful visual
performance model for multicore architectures. *Communications of the ACM*
52(4), 2009.

[2] Y. Leviathan, M. Kalman, Y. Matias. Fast inference from transformers via
speculative decoding. *ICML*, 2023.

[3] C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, J. Jumper.
Accelerating large language model decoding with speculative sampling.
*arXiv:2302.01318*, 2023.

[4] G.-I. Yu, J. Jeong, G.-W. Kim, S. Kim, B.-G. Chun. Orca: a distributed
serving system for transformer-based generative models. *OSDI*, 2022.

[5] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez,
H. Zhang, I. Stoica. Efficient memory management for large language model
serving with PagedAttention. *SOSP*, 2023.

[6] R. Pope, S. Douglas, A. Chowdhery, J. Devlin, J. Bradbury, J. Heek,
K. Xiao, S. Agrawal, J. Dean. Efficiently scaling transformer inference.
*MLSys*, 2023.

[7] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. FlashAttention: fast and
memory-efficient exact attention with IO-awareness. *NeurIPS*, 2022.

[8] E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. GPTQ: accurate
post-training quantization for generative pre-trained transformers. *ICLR*,
2023.

[9] T. Dettmers, L. Zettlemoyer. The case for 4-bit precision: k-bit inference
scaling laws. *ICML*, 2023.
