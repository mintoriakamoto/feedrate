# The served lane

Three captures taken from a live `llama-server` on the same card the rest of the
repository measures, on 8 December 2026. Every other directory here measures a
pass in isolation. This one measures what an API client receives.

## Lane under test

| setting | value |
|---|---|
| alias | `qwen38-27b-cyber` |
| endpoint | `http://127.0.0.1:8082/v1/chat/completions` |
| slots | **1** (no `--parallel` flag; llama.cpp default) |
| context | 262 144, all of it on the single slot |
| drafter | `--spec-type draft-dflash2`, `--spec-draft-n-max 8`, probabilistic |
| GPU | CMP 170HX, 1410 MHz, 27 787 MiB resident |

The slot count matters more than any other row. With one slot, concurrent
requests queue instead of batching, and the batching lever this paper prices is
unavailable. That is a configuration choice: the same 262 144 tokens could be
split across eight 32 768-token slots.

## Files

| file | produced by | contents |
|---|---|---|
| `workload.json` | `measurement/served_workload.py` | one stream at three output caps, concurrency 1/2/4/8 against serial, eight 30-token tool calls |
| `decompose.json` | `measurement/served_decompose.py` | prompt ms, generation ms and the unaccounted remainder, fresh and repeated prompts |
| `prefill.json` | `measurement/served_prefill.py` | prompt processing at 124 to 21 969 tokens, `cache_prompt: false` |

The drivers live in `measurement/` beside the other re-measurement scripts.
Each is stdlib-only, reads no files and writes only to stdout. To
re-measure, point `ENDPOINT` at a live lane and run it:

    python3 measurement/served_workload.py > data/raw/served-lane/workload.json

## What was redacted

Nothing. The captures contain no hostname, no user name, no path and no
credential. The endpoint is loopback. The only identifying strings are the model
alias, the GGUF's `system_fingerprint` and the timings the server itself returns.

## The three results these files support

1. **The law predicts a real served pass.** `llama-server` does not report a
   pass count, but `passes = predicted_n - draft_n_accepted`, because every pass
   emits one base token plus the drafts it accepted. At 6.4–7.7 rows a pass the
   law is 7–9 % high through a different binary running a drafter.
2. **Concurrency delivers 1.00×.** 0.99×, 1.00×, 1.00×, 1.01× at 1, 2, 4 and 8
   concurrent requests against the same count served serially. At 8 concurrent
   the slowest request is 8.0× the fastest.
3. **A real call pays a charge the tool price does not contain.** 293 ms of
   prompt processing for four new tokens on a cache hit; 13–22 % of a call is
   accounted for by the server's own two timers and 1.2–1.4 ms by the HTTP
   crossing, so the remainder is fixed per-request work before any token is
   generated.

`src/served_lane.py` recomputes all three from these files, and
`src/reproduce.py --check` pins the numbers.
