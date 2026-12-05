# vLLM 0.32, Qwen3-14B, warm (one H100)

`bench/vllm_bench.py` (one full-length warm-up per batch size, then the median of 3; 128 prompt and 128 new tokens,
`gpu_memory_utilization` 0.9, `max_model_len` 4096). The greedy tokens
of the fixed prompts are identical in every row (`greedy_sha` 117ec7bf3775a568).

| run | graphs | prefetch | layers compressed | KV-cache tokens | tok/s b=1 | b=16 | b=64 |
|---|---|---|---|---|---|---|---|
| plain | eager | - | - | 266,240 | 35.6 | 564.6 | 2168.9 |
| plain | full | - | - | 261,152 | 84.6 | 1313.8 | 4584.4 |
| cmx | eager | none | 40/40 | 316,384 | 15.2 | 243.3 | 949.9 |
| cmx | eager | compact | 40/40 | 312,352 | 16.0 | 254.7 | 993.7 |
| cmx | full | none | 40/40 | 311,296 | 15.4 | 245.3 | 956.3 |
| cmx | full | compact | 40/40 | 307,248 | 16.2 | 255.1 | 996.6 |
| cmx, the dial | full | compact | 20/40 | 280,288 | 25.4 | 402.6 | 1546.3 |

Against plain in full graphs, cmx (full, compact) gives 18% more KV cache and is 4.6-5.2x slower; the dial with
half the layers compressed gives 7% more KV cache and is 3.0-3.3x slower (1.6x faster than all compressed). `full` with `compact` failed in an earlier job (CUDA graph
capture: forwards without the logits left the decode-ahead order at the output head). `cmx_vllm.attach` now keeps an
untied head out of that order in a graph; it is decoded when the logits processor runs.
