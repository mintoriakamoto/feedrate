# Privacy

## What this repository contains

Measurements. Every file under `data/raw/` is benchmark output: milliseconds,
token counts, flags, queue depths, tensor sizes, and the model and device
strings the benchmark binaries print into their own JSON.

It does **not** contain:

* prompts, completions, conversation text, or any sampled token,
* API keys, tokens, passwords, certificates, or `.env` files,
* hostnames, usernames, email addresses, or public IP addresses,
* MAC addresses, serial numbers, UUIDs, or device paths on any bus,
* analytics, telemetry, or a user identifier of any kind.

Each exclusion above is a test, not a promise:
`tests/test_contract.py::RepositoryHygiene.test_no_host_identifiers_anywhere_in_the_tree`
fails on a PCI bus address, a MAC address, a device UUID or a home path anywhere
in the tree. It exists because three of them had reached the published files
before it did.

The only network address in the tree is `http://127.0.0.1:8082`, recorded in
`data/raw/prefix/probe.log` because that is the loopback port the probe called.
It names no machine and identifies nobody. No measurement was taken over a
network; every socket in the original work was loopback or local CUDA.

## Two paths, normalised

The benchmark binaries emit absolute paths in their JSON. Before publication,
two host-specific prefixes were replaced, and nothing else in those files was
touched:

| original field | published token | where |
|---|---|---|
| the model-store path of the checkpoint under test | `<MODEL_STORE>/…/model.gguf` | `data/raw/lane-sweep7b/verify*.jsonl` |
| the llama.cpp build directory | `<LLAMA_CPP>/…` | same files, if present |
| the operator's home prefix, wherever it appeared | `<HOME>/…` | same files, if present |

The exact strings are not reproduced here, because reproducing them would defeat
the substitution. They live only in the unpublished originals.

The substitutions are exact-string, applied to two files, and the checksums in
`data/SHA256SUMS` cover the published bytes. Timings, flags and token counts are
byte-identical to what the benchmark wrote. `docs/PROVENANCE.md` records the
transformation and the date.

The model name `qwen38-27b-cyber` appears because it is the artifact under
measurement, not because it belongs to anyone. The card model (`NVIDIA CMP
170HX`) and CPU model (`AMD Ryzen 9 9950X`) appear because a timing without the
hardware is not a measurement. Both are product strings, not personal data.

## What happens when you run it

Nothing leaves your machine. There is no download step at runtime, no update
check, no crash reporter, no analytics endpoint, and the code cannot open a
socket — an import of `socket`, `ssl`, `http`, `urllib` or `requests` fails the
test suite.

`src/reproduce.py` starts sibling modules as child processes with the running
interpreter. That is local execution, not data collection.

`--json <path>` writes exactly where you point it. Nothing is written to a
temporary directory, a cache directory, or your home directory by default.

`./install.sh` is the one exception, and it writes only symlinks: one per
harness skills directory it detects, and `~/.local/bin/feedrate`. No file
content leaves the checkout, nothing is uploaded, and `--uninstall` removes only
links whose target is this clone. `--list` prints the exact paths first.

## If you bring your own data

The tools accept `--curve <dir>` and `--directory <dir>`. Your paths stay in
your process; nothing is uploaded, and no generated table embeds an absolute
path. If you publish a table produced from your own measurements, that file
contains only the numbers you generated.

## Licensing and reuse

Code is MIT (`LICENSE`). The measurements are facts about hardware and are
published under the same terms. Cite the paper rather than the numbers alone;
`CITATION.cff` has the entry.
