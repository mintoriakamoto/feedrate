#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
#
# Reproduce the multi-sequence rows of the pass law with an independent binary.
#
# The claim: rows that belong to DIFFERENT sequences, with different prompt
# lengths, ride one llama_batch, and the cost of that pass is T(M) from the
# fitted law -- not the sum of M independent passes.
#
# `llama-batched-bench` builds one llama_batch with -npl sequences, gives each a
# different -npp, and reports wall time per phase.  It shares no code path with
# the verify curve, so agreement is a second measurement of the same law.
#
# law: T(M) = 26.578 + 0.3848*M + 0.02608*M^2 ms
#
# Configuration: export the four variables below.  Nothing here assumes a
# particular home directory, device UUID or checkout location.
#
#   LLAMA_BIN   directory holding llama-batched-bench and its shared libraries
#   MODEL       path to the .gguf under test
#   CUDA_LIBS   optional extra directory for the CUDA runtime libraries
#   OUTDIR      where the jsonl results are written (default: ./hetero-out)
set -uo pipefail

: "${LLAMA_BIN:?set LLAMA_BIN to the llama.cpp bin directory}"
: "${MODEL:?set MODEL to the gguf path}"
OUTDIR=${OUTDIR:-$(pwd)/hetero-out}
mkdir -p "$OUTDIR"

export LD_LIBRARY_PATH="$LLAMA_BIN${CUDA_LIBS:+:$CUDA_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

run() {           # run <label> <npp> <ntg> <npl> [extra...]
  local label=$1 npp=$2 ntg=$3 npl=$4; shift 4
  echo "=== $label  npp=$npp ntg=$ntg npl=$npl $* ==="
  "$LLAMA_BIN/llama-batched-bench" -m "$MODEL" -c 8192 -b 8192 -ub 512 \
      -ngl 999 -fa on -npp "$npp" -ntg "$ntg" -npl "$npl" \
      --output-format jsonl "$@" \
      > "$OUTDIR/$label.jsonl" 2> "$OUTDIR/$label.err"
  echo "rc=$? lines=$(wc -l < "$OUTDIR/$label.jsonl")"
  tail -2 "$OUTDIR/$label.err"
}

# 1. heterogeneous prompt lengths in ONE batch: 32/64/128/256 tokens for four
#    sequences, 480 rows, which is <= ub 512 so the prefill is one forward.
run hetero4 32,64,128,256 64 4

# 2. M sweep with a heterogeneous mix of the same shape, one row per sequence,
#    so M = npl exactly: the marginal-row curve in a second harness.
run scale1  128 64 1
run scale2  64,128 64 2
run scale3  32,64,128 64 3
run scale4  32,64,128,256 64 4
run scale8  128 64 8
run scale16 128 64 16
run scale32 128 64 32

# 3. same total prompt work, one sequence vs four: isolates "same bytes, more
#    guests" from "more bytes".
run one256  256 64 1
run four64  64 64 4

# 4. dense (no speculation) at M=1/4: the serving lane is speculative, but the
#    law has to hold for a plain decode too.
run dense1  128 64 1
run dense4  32,64,128,256 64 4

echo "done: $OUTDIR"
