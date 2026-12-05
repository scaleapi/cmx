# Hot-swapping 11 Llama-3.1-8B fine-tunes on one H100 (partial: bf16 only)

`bench/hotswap_bench.py` with the shared trace: the 11 fine-tunes in the size table below over `unsloth/Meta-Llama-3.1-8B`,
`--zipf 1.0 --seed 0 --requests 200 --prompt-len 128 --new-tokens 32`, budgets 56 and 40 GB, LRU eviction to pinned
host memory. One H100 80GB ( transformers 4.57.1, torch 2.13). Each
fine-tune was downloaded at its pinned revision, resharded like the base (`bench/reshard_like.py`) and compressed
given the base and alone with `-s 32`.

Pod resources (`resources.json`): cgroup memory limit 206.2 GB (the node has 2.1 TB, but the pod may use only
this), 27 TB free disk. All 11 fine-tunes fit in pinned host memory (11 x 16.06 GB = 176.7 GB) once the pinned
memory is allocated at its exact size (`cmx_torch.pinned_empty`; torch's pinned allocator rounds every block up to
a power of two, so the 5 GB shards took 8 GiB each and 10 fine-tunes would not have fit). Peak cgroup memory in
the bf16 policy: 206.2 GB, page cache included.

## Results

| budget GB | policy | fine-tunes that fit | hit rate | swaps | swap s (total) | p50 latency s | p95 latency s | tok/s | logits equal |
|---|---|---|---|---|---|---|---|---|---|
| 56 | bf16 | 3 | 0.440 | 112 | 127.6 | 2.14 | 2.25 | 19.0 | 11/11 |
| 40 | bf16 | 2 | 0.270 | 146 | 163.9 | 2.16 | 2.23 | 17.1 | 11/11 |
| 56, 40 | cmx_ref, cmx_alone | not measured (see below) | | | | | | | |

A bf16 swap copies 16.06 GB at about 14.1 GB/s (1.14 s). Latency and tok/s include the swaps; a request is
32 tokens at batch 1.

**cmx_ref and cmx_alone did not run.** In this job they ran out of GPU memory while the 11 tenants were loaded:
`Group.offload` kept the packed bytes alive through the decode plans' references, so offloading freed nothing (fixed
in `python/cmx_torch.py`, with an emulator check). A follow-up job with only those two policies
was then killed with no results posted, most likely for host memory: each tenant also kept its
archives' bytes, read whole by `Archive`, beside the pinned copy (2 x 10.6 GB per fine-tune for cmx_alone, 233 GB
in all). `hotswap_bench.py` now drops those bytes once a tenant is packed. cmx_ref on the same trace is in `../hotswap-transcode-h100/`; cmx_alone was not rerun.

## Sizes per fine-tune (`sizes.json`)

| fine-tune | BF16 bytes | archive given the base | % | archive alone | % |
|---|---|---|---|---|---|
| instruct | 16,060,556,376 | 6,220,554,018 | 38.7 | 10,521,677,084 | 65.5 |
| r1distill | 16,060,556,376 | 7,975,839,320 | 49.7 | 10,606,092,476 | 66.0 |
| hermes3 | 16,060,556,376 | 5,400,433,208 | 33.6 | 10,606,433,002 | 66.0 |
| tulu3sft | 16,060,687,448 | 6,107,213,178 | 38.0 | 10,607,643,034 | 66.0 |
| tulu3dpo | 16,060,687,448 | 6,108,062,637 | 38.0 | 10,607,844,090 | 66.0 |
| tulu3 | 16,060,687,448 | 6,108,627,436 | 38.0 | 10,608,046,264 | 66.0 |
| tulu31 | 16,060,687,448 | 6,112,168,543 | 38.1 | 10,608,060,710 | 66.0 |
| openmath2 | 16,060,556,376 | 8,161,053,340 | 50.8 | 10,363,250,676 | 64.5 |
| nemotron | 16,060,556,376 | 9,084,167,065 | 56.6 | 10,602,727,656 | 66.0 |
| huatuo | 16,060,556,376 | 6,236,781,723 | 38.8 | 10,604,311,006 | 66.0 |
| skywork | 16,060,556,376 | 8,818,900,386 | 54.9 | 10,570,733,292 | 65.8 |

All 11 given the base: 76.3 GB (43.2% of 176.7 GB); alone: 116.3 GB (65.8%). The Tulu models' embedding and
output head (larger vocabulary) are coded alone inside their given-base archives.
