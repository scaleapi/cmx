# Hot-swapping fine-tunes transcoded on load to plain bfloat16 (one H100)

2026-12-04. `bench/hotswap_bench.py` on the shared trace: 11 Llama-3.1-8B
fine-tunes (all of them; the pod had a 206 GB memory limit, `resources.txt`), `--zipf 1.0 --seed 0 --requests 200
--prompt-len 128 --new-tokens 32`, budgets 56 and 40 GB. Archives are `-s 32`, given `unsloth/Meta-Llama-3.1-8B`
(the Tulu embeddings and heads are coded alone). Each policy ran in its own process (`hs_56.json`, `hs_40.json` merge
them). The job ran this commit's code, except a later one-line fix to two-tier's `fit_at_most` for the case where
only lean fine-tunes fit, which does not occur here. Every policy's logits on the fixed batch equal transformers' own load for all 11 fine-tunes. For
`cmx_two_tier` they are also equal after a demotion to compressed and a promotion back.

- `cmx_transcode`: only bfloat16 copies are resident (16.06 GB each in the budget). On a miss the compressed bytes
  are copied from pinned host memory (pcie), decoded once on the GPU given the base (decode,
  `CompressedModel.materialize`), and the compressed copy is freed. The fine-tune then runs as plain bfloat16.
- `cmx_two_tier`: warm fine-tunes keep their compressed bytes on the GPU. Each request makes its fine-tune hot
  (bfloat16, compressed copy kept). Room is made by demoting the oldest hot fine-tunes first (free), then dropping
  the oldest warm ones to host memory. When bfloat16 plus compressed exceeds the room (at 40 GB: r1distill,
  openmath2, nemotron, skywork), the fine-tune goes hot without its compressed copy ("lean").

| budget | policy | fit | hit rate | swaps | swap s: pcie + decode | per swap s | p50 s | p95 s | tok/s | peak GB | logits equal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 56 | bf16 | 3 | 0.440 | 112 | 127.0 + 0 | 1.13 | 2.15 | 3.24 | 14.4* | 48.2 | 11/11 |
| 56 | cmx_ref | 6 | 0.595 | 81 | 39.0 + 0 | 0.48 | 2.30 | 2.92 | 13.3 | 55.8 | 11/11 |
| 56 | cmx_transcode | 2 | 0.270 | 146 | 73.2 + 10.8 | 0.50 + 0.074 | 1.73 | 1.96 | 19.4 | 58.3 | 11/11 |
| 56 | cmx_two_tier | 1 hot + 2 warm | 0.130 hot, 0.355 on GPU | 174 (45 warm, 129 cold) | 64.9 + 12.8 | 0.37 + 0.074 | 1.71 | 1.98 | 19.8 | 55.9 | 11/11, 11/11 |
| 40 | bf16 | 2 | 0.270 | 146 | 164.5 + 0 | 1.13 | 2.13 | 2.37 | 17.0 | 32.2 | 11/11 |
| 40 | cmx_ref | 3 | 0.350 | 130 | 64.7 + 0 | 0.50 | 2.45 | 2.89 | 12.9 | 39.8 | 11/11 |
| 40 | cmx_transcode | 1 | 0.130 | 174 | 87.9 + 12.6 | 0.51 + 0.073 | 1.54 | 2.33 | 20.0 | 42.3 | 11/11 |
| 40 | cmx_two_tier | 1 (2 seen) | 0.130 hot, 0.185 on GPU | 174 (11 warm, 163 cold) | 83.2 + 12.6 | 0.48 + 0.072 | 1.55 | 1.85 | 20.9 | 48.5 | 11/11, 11/11 |

"fit" counts fine-tunes resident at once: the smallest first, or for two-tier one hot plus the most warm. tok/s is
over the whole stream, swaps included. Fixed GPU memory: none for bf16, 17.5 GB for cmx_ref, and 17.1 GB for the
transcoding policies (the base, one shared buffer without decoding ahead, parse tables).

What it shows:
- A transcoded miss costs about 0.5 s of PCIe for 5.4 to 9.1 GB of compressed bytes (about 13.5 GB/s) plus 74 ms
  of decode given the base. That decode is the predicted ~70 ms at ~220 GB/s. bf16 pays 1.13 s per miss. Once
  loaded, the fine-tune runs at plain bfloat16 speed, so the transcoding policies have the highest tok/s and the
  lowest p50 at both budgets. cmx_ref hits more often but decodes on every token (about 13 tok/s).
- Two-tier and transcode come out about even. At 56 GB, keeping compressed copies on the GPU means only one bfloat16
  copy fits, not two (hot hit rate 0.13 vs 0.27). But 45 of the misses are decode-only (74 ms), so tok/s is 19.8
  vs 19.4 and p95 is about the same.
- Caveats. (1) The transient compressed copy during a miss is not counted in the budget, so peak memory exceeds it
  by up to 9 GB. (2) *bf16 at 56 GB ran slower here than in the run in `../hotswap-11ft-h100/` of the same configuration (its
  18.95 tok/s, p95 2.25 s; same swaps and swap seconds). At 40 GB the two runs agree (376 s vs 375 s). This pod
  held 11 x 16 GB pinned at the 206 GB memory limit. (3) `PYTORCH_CUDA_ALLOC_CONF=pinned_max_round_threshold_mb:64`
  was set, because without it torch pins 8.6 GB for a 5 GB block. It affects host memory only.
  (4) Batch 1 and 32 new tokens per request, so swap cost weighs heavily. The 128-token prompt is included in the
  latencies.
