# One decode buffer or two (`bench/infer_bench.py`, H100)

Does running with one decode buffer (no `prefetch`: each layer is decoded just before it runs) ever beat compact mode
(`prefetch="compact"`: two buffers, each layer decoded while the previous one computes)? One buffer saves memory, so
the question is whether that memory ever buys a larger batch or more speed.

Settings: `-s 32` archives, 512-token prompt, 128 new tokens (Qwen3-14B long-prompt runs: 2048), a full-length warm-up,
then the median of 3 runs. Qwen3-14B and QwQ-32B ran on one H100; Llama-3.3-70B-Instruct on two. Logits and greedy
generations are identical in every run (`logits_sha`, `greedy_sha`). Tokens/s:

| model | mode | batch 1 | 16 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| Qwen3-14B | one buffer (a, b) | 13.99, 13.94 | 206.6, 206.4 | 682.8, 681.2 | 1101, 1100 | 1599, 1593 |
| | two buffers (a, b) | 14.78, 14.68 | 218.8, 218.2 | 712.1, 711.2 | 1140, 1138 | 1636, 1636 |
| QwQ-32B | one buffer (a, b) | 6.60, 6.59 | 98.8, 98.7 | 333.0, 332.3 | 544.8, 544.1 | out of memory |
| | two buffers (a, b) | 7.00, 7.00 | 104.9, 104.9 | 349.8, 349.9 | 565.2, 565.0 | out of memory |
| Llama-3.3-70B | one buffer (run 2) | 3.30 | 49.9 | 168.5 | 280.5 | |
| | two buffers, 40/40 layers | 3.49 | 52.7 | 176.5 | 291.5 | |

Two buffers are faster at every batch size and on every model: by 5.5–6.1% at batch 1, shrinking to 2.5–3.9% at the
largest batch that fits, as the decode becomes a smaller share of each step. With a 2048-token prompt (Qwen3-14B,
batches 1, 8, 32) the margin is 6.1%, 6.0% and 4.7%. One buffer saves 0.7 GB (14B), 1.0 GB (32B) and 3.8 GB (70B, two
GPUs), and in no case does that let a larger batch run: the largest batch that fits is the same in both modes (14B:
256, 384 runs out of memory; 32B: 128, 160 runs out; 70B: 128, 192 runs out). Runs `a` and `b` of each pair were made
in A-B-B-A order on one machine; they agree within 0.8%. The one-buffer QwQ-32B long-prompt run is missing: the job was
stopped before it ran.

## Llama-3.3-70B on two GPUs: the layer split

`load_model(device_map=[...])` used to put 41 of the 80 layers on the first GPU and 39 on the second. The first GPU,
which also holds the embedding, then ran out of memory first: in compact mode batch 128 failed on GPU 0 (77.4 GB) while
GPU 1 stayed at 49.2 GB (`r_l70_compact_split41_run1.json`), and only one buffer fitted it (`r_l70_sync_run1.json`,
`_run2`). Two things put the extra layer there: the output head was counted twice (for logits that generation no
longer materializes), and a layer went to the first GPU whenever it started below the halfway mark, so the final
norm's 16 KB on the last GPU was enough to move a whole layer. Dropping the double count alone still gave 41/39 (same
memory and out-of-memory result, `r_l70_compact_split41_run2.json`). The split is now `cmx_torch.split_layers`, which
puts each layer on the device its middle falls on, and gives 40/40.

With it, compact mode runs batch 128 with peaks of 77.1 and 75.6 GB (`r_l70_compact_split40_fixed.json`, this
commit's code: 3.49, 52.6, 176.5 and 291.5 tokens/s at batches 1, 16, 64 and 128). The earlier runs that moved the
layer with a test switch in the job's copy of `cmx_torch.py` gave the same numbers (`r_l70_compact_split40.json`).
PyTorch's `expandable_segments:True` alone also fits batch 128 at the old split, with 0.7 GB to spare
(`r_l70_compact_split41_expand.json`); with the even split it changes nothing (`r_l70_compact_split40_expand.json`).
Batch 192 runs out of memory in every mode, as it does for DFloat11.

Against DFloat11 (`../final-warm-h100/r_l70_df11.json`: 3.03, 45.9, 157.1 and 264.3 tokens/s at batches 1, 16, 64 and
128), compact mode with the even split is 15%, 15%, 12% and 10% faster.

Each result also records every GPU's allocated and free memory after loading (`gpu_alloc_after_load`,
`gpu_free_after_load`), every GPU's peak per batch (`peak_per_gpu`), and PyTorch's message when a batch runs out of
memory (`oom_msg`).
