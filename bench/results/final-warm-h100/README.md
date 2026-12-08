# Warm transformers runs on H100 (`bench/infer_bench.py`)

Qwen3-14B and QwQ-32B on one H100 80GB; Llama-3.3-70B (`r_l70_*`) on two. Each configuration got one full-length
warm-up, then the median of 3 runs. cmx archives use `-s 32` with `prefetch="compact"`. Logits and greedy
generations are identical in every mode (`logits_sha`, `greedy_sha`).

- `weights_gpu_bytes` and `peak_bytes` count PyTorch's allocator only. cmx's parse tables, which `libcmxgpu`
  allocates itself, are not in them. `kv_capacity_tokens` comes from the GPU's free memory after loading, so it
  counts everything.
- In `r_l70_cmx32_compact.json`, `largest_group_gbps` and `decode_pass_gbps` are not valid. These runs timed decodes
  with CUDA events on the current GPU only, which misses the decodes on the second GPU. `bench/infer_bench.py` now
  synchronizes every GPU and uses the wall clock when `--gpus` is above 1. The throughput figures (`throughput`) were
  timed after a full synchronization and are valid.
