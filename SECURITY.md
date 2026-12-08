# Security policy

## What this software is

A read-only analysis package. It reads benchmark files that ship in `data/raw/`,
performs least-squares fits and integer arithmetic, and prints or writes JSON.
It does not load a model, does not touch a GPU, and does not open a socket.

That narrow role is the security argument, and it is enforced by a test rather
than promised in prose (`tests/test_contract.py::RepositoryHygiene`).

## Attack surface

| surface | exposure | mitigation |
|---|---|---|
| Python imports | stdlib only, no third-party packages | nothing to pin, nothing to hijack via a transitive dependency |
| network | none | `socket`, `ssl`, `http`, `urllib`, `requests`, `ftplib`, `smtplib` are banned by test from every module except the orchestrator, which does not import them either |
| process execution | `src/reproduce.py` only | fixed argv list, `shell=False`, interpreter and script path both constants |
| code execution | none | no `eval`, `exec`, `pickle`, `marshal`, `yaml.load`; JSON is the only parse format |
| files read | `data/raw/**`, or a directory passed with `--curve` / `--directory` | a hostile directory can at worst raise a parse error; nothing is executed |
| files written | `tables/**`, or the path passed to `--json` | no path is created outside the path you name |
| installer | `install.sh` | creates symlinks only, never copies content, never uses sudo or the network; `--force` still refuses to delete a directory that is not this skill |
| data integrity | bundled measurements | `data/SHA256SUMS`, verified by test on every run |

## Data integrity

Every file under `data/raw/` is checksummed. `make test` fails if a byte
changed, so a corrupted checkout cannot silently produce a different paper.
The raw JSON is measurement metadata only: timings, flags, tensor sizes, card
and CPU model strings. It contains no prompts, no completions, no credentials
and no network identifiers. See `PRIVACY.md` for the two host paths that were
normalised, and `docs/PROVENANCE.md` for the transformation.

## Reporting a vulnerability

Use GitHub's **Report a vulnerability** (Security → Advisories) on
`mintoriakamoto/pass-priced-form`. If that is unavailable, open an issue that
describes the impact without a working exploit.

Please include: the commit, the command, what you expected, and what happened.
An acknowledgement follows within seven days. There is no bounty; this is a
preprint artifact, not a service.

## Supported versions

The `main` branch only. There are no releases, no backports and no LTS. A
finding against an old commit is welcome, but the fix lands on `main`.

## What is explicitly out of scope

* The correctness of the upstream inference engine measured here
  (`llama.cpp`, kerv). Report those upstream.
* Numerical disagreement with a measurement you cannot reproduce. The raw
  files and the exact invocations are in the repository; a claim of a different
  number needs a different artifact, not a different opinion.
* The hardware. A card that throttles, a BIOS that hides an NVMe device, or a
  PSU that drops a GPU is an operations problem, documented in `docs/`.
