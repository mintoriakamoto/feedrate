# Every number the paper quotes

Regenerate with `make tables`.  Each row names the script that computes
the value and the raw file it reads, so a moved number is traceable.

| value | unit | what | script | raw |
|---:|---|---|---|---|
| 26.577617 | ms | fixed pass, single regime | `src/cost_law.py` | `data/raw/lane-sweep7b/verify*.jsonl` |
| 0.38476201 | ms/row | linear row price, single | `src/cost_law.py` | `data/raw/lane-sweep7b/verify*.jsonl` |
| 0.026075788 | ms/row^2 | attention term, single | `src/cost_law.py` | `data/raw/lane-sweep7b/verify*.jsonl` |
| 31.925617 | rows | phase boundary, single | `src/cost_law.py` | `data/raw/lane-sweep7b/verify*.jsonl` |
| 639.42381 | GB/s | feed of one weight pass | `src/cost_law.py` | `16,994,361,344 B divided by the fixed cost` |
| 25.512595 | ms | fixed pass, multi-tenant | `src/multi_tenant_fit.py` | `data/raw/hetero/*.jsonl` |
| 1.314646 | ms/row | linear row price, multi-tenant | `src/multi_tenant_fit.py` | `data/raw/hetero/*.jsonl` |
| 0.053213864 | ms/row^2 | attention term, multi-tenant | `src/multi_tenant_fit.py` | `data/raw/hetero/*.jsonl` |
| 21.896007 | rows | phase boundary, multi-tenant | `src/multi_tenant_fit.py` | `data/raw/hetero/*.jsonl` |
| 7.6491808e+11 | rows/s | kerv decide_z, L2 resident | `src/weightless_limit.py` | `data/raw/kerv/sustained.json` |
| 956.1476 | GB/s | kerv decide_z feed, L2 resident | `src/weightless_limit.py` | `data/raw/kerv/sustained.json` |
| 6.6183715e+11 | rows/s | kerv decide_z, past L2 | `src/weightless_limit.py` | `data/raw/kerv/sustained.json` |
| 2.8728724e+11 | rows/s | kerv decide_2bit | `src/weightless_limit.py` | `data/raw/kerv/sustained2.json` |
| 2.3441371e+12 | answers/s | kerv decide_multi, M=16 | `src/weightless_limit.py` | `data/raw/kerv/sustained2.json` |
| 11.829647 | us | launch overhead per call | `src/weightless_limit.py` | `data/raw/kerv/measured.json compared with sustained.json` |
| 10.458636 | cards | cards needed for 8e12 decisions/s | `src/weightless_limit.py` | `8e12 divided by the measured rate` |
| 2.0329687e+10 | decisions | kerv decisions per lane fixed cost | `src/weightless_limit.py` | `measured rate times 26.5776 ms` |
| 393.5132 | pass/s | 8e12 decisions/s in weight passes | `src/weightless_limit.py` | `8e12 divided by decisions per fixed cost` |
| 658.65248 | ms | eight tool calls, batched | `src/tool_pricing.py` | `the pass law plus the acceptance curve` |
| 2856.0655 | ms | eight tool calls, one per pass | `src/tool_pricing.py` | `the pass law plus the acceptance curve` |
| 4.93 | x | batching the generation term alone | `src/tool_pricing.py` | `the pass law plus the acceptance curve` |
| 4.3362252 | x | batching with crossings included | `src/tool_pricing.py` | `generation plus decision plus transport` |
| 84.892568 | % | model time as a share of the batched cost | `src/tool_pricing.py` | `the pass law plus the acceptance curve` |
| 7.6491808e+11 | rows/s | decision kernel, one row per call | `src/tool_pricing.py` | `data/raw/kerv/sustained.json` |
| 12.438185 | ms | subprocess spawn, per hook | `src/bench_transport.py` | `data/raw/dispatch/transport.json` |
| 1.0096816 | x | concurrency on one slot, eight requests | `src/served_lane.py` | `data/raw/served-lane/workload.json` |
| 8.8227846 | % | law error on a real served pass | `src/served_lane.py` | `data/raw/served-lane/workload.json` |
| 150.15496 | tok/s | one served stream, drafter on | `src/served_lane.py` | `data/raw/served-lane/workload.json` |
| 933.05876 | tok/s | prefill at 21969 tokens | `src/served_lane.py` | `data/raw/served-lane/prefill.json` |
| 774.78762 | ms | one fresh tool call on the lane | `src/served_lane.py` | `data/raw/served-lane/decompose.json` |
| 2.1658817 | x | artifact optimism against eight real calls | `src/served_lane.py` | `data/raw/served-lane/decompose.json` |
| 243.77 | ms | per-request charge, plain | `src/served_placement.py` | `data/raw/served-placement/prompt.json` |
| 353.13 | ms | per-request charge, drafter on | `src/served_placement.py` | `data/raw/served-placement/prompt.json` |
| 9.64 | x | charge against the benchmark pass | `src/served_placement.py` | `data/raw/served-placement/prompt.json` |
| 2.633 | x | eight requests, plain, eight slots | `src/served_placement.py` | `data/raw/served-placement/matrix.json` |
| 1.225 | x | eight requests, drafter on | `src/served_placement.py` | `data/raw/served-placement/matrix.json` |
| 72.39 | tok/s | one tool call, best placement | `src/served_placement.py` | `data/raw/served-placement/toolcalls.json` |
| 116.868 | ms | context checkpoint inside one request | `src/served_checkpoint.py` | `data/raw/served-checkpoint/capture.json` |
| 47.4 | percent | checkpoint share of the prompt-eval window | `src/served_checkpoint.py` | `data/raw/served-checkpoint/capture.json` |
| 1.34 | GB/s | checkpoint copy rate | `src/served_checkpoint.py` | `data/raw/served-checkpoint/capture.json` |
| 148.5 | MiB | recurrent state computed from the header | `src/served_checkpoint.py` | `data/raw/served-checkpoint/capture.json` |
| 161 | ms | saved per short request by `-ctxcp 0` | `src/served_checkpoint.py` | `data/raw/served-checkpoint/capture.json` |
| 4.49 | x | cost of `-ctxcp 0` on a repeated long prompt | `src/served_checkpoint.py` | `data/raw/served-checkpoint/capture.json` |
| 0.24 | ms | the same buffer, device to device | `src/served_checkpoint.py` | `data/raw/served-checkpoint/bus.json` |
| 93.634 | ms | the same buffer, device to host | `src/served_checkpoint.py` | `data/raw/served-checkpoint/bus.json` |
| 390.1 | x | device copy against host copy | `src/served_checkpoint.py` | `data/raw/served-checkpoint/bus.json` |
| 80.4 | percent | checkpoint charge against a raw host copy | `src/served_checkpoint.py` | `data/raw/served-checkpoint/bus.json` |
| 1.51 | GB/s | marginal rate as the checkpoint grows | `src/served_checkpoint.py` | `data/raw/served-checkpoint/bus.json` |
| 655.1 | GB/s | the same buffer, device to device, decimal | `src/served_checkpoint.py` | `data/raw/served-checkpoint/bus.json` |
| 29.2 | ms | the same charge in a x16 Gen2 slot | `src/served_checkpoint.py` | `data/raw/served-checkpoint/bus.json` |
| 58.4 | ms | the same charge if the endpoint is Gen1 x16 | `src/served_checkpoint.py` | `data/raw/served-checkpoint/bus.json` |
| 509.7 | ms | one drafted call, checkpoints on | `src/served_checkpoint.py` | `data/raw/served-checkpoint/capture.json` |
| 325.7 | ms | one drafted call, checkpoints off | `src/served_checkpoint.py` | `data/raw/served-checkpoint/capture.json` |
| 4077 | ms | eight drafted calls, checkpoints on | `src/served_checkpoint.py` | `data/raw/served-checkpoint/capture.json` |
| 2550 | ms | eight drafted calls, checkpoints off | `src/served_checkpoint.py` | `data/raw/served-checkpoint/capture.json` |
