# Could decoding cmx weights inside the matrix multiply beat plain BF16 on an H100?

## 1. The bound (written before measuring)

Symbols, per transformer layer: `W` weights; `BW` the achieved HBM bandwidth (bytes/s); `r` the coded size over the
BF16 size (cmx alone: 0.664); `R_dec` the in-kernel decode rate (weights/s); `F` the achieved BF16 tensor-core rate
(FLOP/s); `B` the batch (tokens per step).

- Plain BF16: `t_bf16(B) ~ max(2W / BW, 2·B·W / F)`. At small batch it is `2W / BW`.
- A fused kernel (read the coded weights, decode them on the SMs, feed the tensor cores) needs at least
  `t_fused(B) >= max(r·2W / BW, W / R_dec, 2·B·W / F)`.
  That is the optimistic case: decoding overlaps perfectly with memory and with the MMA, at the full-GPU decode rate.
  In reality the decode runs on the same SMs as the GEMM: the same issue slots, registers and shared memory.
  - Our decoder holds a 72 KiB table (alone) or a 48 KiB table (given the base) plus 32–48 KiB of stream rings per
    16-warp block in shared memory. A Hopper GEMM wants most of the 228 KiB for its operand pipeline.
  - The pessimistic case is serial: the decode, plus the GEMM's time above its memory floor:
    `t_fused(B) >= max(r·2W / BW, W / R_dec + t_bf16(B) - t_bf16(1))`.
- **Memory-bound regime (small B).** Fused beats BF16 only if `W / R_dec < 2W / BW`, that is **`R_dec > BW / 2`**.
  - With `BW ~ 3.0e12` B/s that is **`R_dec > 1.5e12` weights/s, or 3.0 TB/s of BF16-equivalent output**.
  - Getting the whole `1 / r = 1.51x` needs `R_dec >= BW / (2r) ~ 2.3e12` weights/s (4.5 TB/s BF16-equivalent).
- **Where our decoder stands** (earlier H100 runs, all SMs, BF16-equivalent output):

  | decoder | GB/s | weights/s | short of 1.5e12 by |
  |---|---:|---:|---:|
  | alone, writing BF16 to HBM | 534 | 2.67e11 | 5.6x |
  | given the base, writing to HBM | 240 | 1.20e11 | 12.5x |
  | ablation, no memory accesses at all | 834 | 4.17e11 | 3.6x |

- **Given the base, there is nothing to gain from fusion for a single model.** Decoding a fine-tune given its base
  reads the base's BF16 weight for every weight it decodes (2 bytes), plus the coded delta. Its HBM traffic per weight
  is therefore above BF16's 2 bytes. Coding given the base saves capacity, not bandwidth.
- **Crossover.** The GEMM does `2B` FLOPs per weight, and the weight is 2 bytes, so the arithmetic intensity is
  `B` FLOP/byte. It becomes compute-bound at `B* = F / BW`. From the data sheet that is 989e12 / 3.35e12 ~ 295; the
  measured value is below.
  - Above `B*`, BF16 time is `2·B·W / F`. A fused kernel cannot be faster there, because it does the same MMA. It can
    at best match BF16, and only if the decode hides behind the MMA: `W / R_dec <= 2·B·W / F`, that is
    `B >= F / (2·R_dec)`. That holds only in the optimistic model; in the serial model fused never matches.
- **Instruction budget (estimate).** An H100 SM issues at most 4 warp-instructions per clock. With 132 SMs at
  1.98 GHz that is about 3.3e13 thread-instructions/s.
  - `R_dec = 1.5e12` leaves about 22 thread-instructions per weight, using the whole GPU and leaving nothing for the GEMM.
  - The 834 GB/s no-memory ablation means about 80 per weight, if it is issue-bound.

## 2. Measurements (one H100 80GB HBM3)

Files: `matmul.json` (step i), `probe.json` (steps ii and iii) and `compress.log`. They were produced by
`bench/fused_bound.py` and `gpu/fused_probe.cu` (built as `libcmxprobe.so`). Every number is the median of 5 runs
after one warm-up, timed with CUDA events.

### Bandwidth and plain BF16 `F.linear` (one layer = the 7 projections)

A 4 GiB device copy runs at 3.03 TB/s (read + write), and a read-only sum at 3.03 TB/s.

| batch | Llama-3.1-8B µs/layer | weight GB/s | TFLOPS | Qwen3-14B µs/layer | weight GB/s | TFLOPS |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 191.0 | 2284 | 2 | 273.9 | 2412 | 2 |
| 4 | 189.0 | 2307 | 9 | 274.6 | 2406 | 10 |
| 16 | 193.3 | 2256 | 36 | 277.4 | 2382 | 38 |
| 64 | 197.0 | 2214 | 142 | 284.5 | 2322 | 149 |
| 128 | 204.8 | 2130 | 273 | 293.2 | 2253 | 288 |
| 256 | 228.2 | 1912 | 489 | 328.5 | 2011 | 515 |
| 512 | 344.3 | 1267 | 649 | 549.8 | 1202 | 615 |
| 1024 | 664.0 | 657 | 673 | 995.3 | 664 | 680 |
| 2048 | 1239.7 | 352 | 721 | 1923.5 | 343 | 703 |
| 4096 | 2893.9 | 151 | 617 | 3824.5 | 173 | 707 |

- The achieved weight bandwidth at small batch is 2.28–2.41 TB/s. The large `gate`/`up`/`down` matrices reach
  2.5–2.65 TB/s; `k`/`v` (8 MiB / 10 MiB) reach only about 0.4 TB/s.
- The bar `R_dec > BW / 2` is therefore **1.14e12 (Llama) to 1.21e12 (Qwen) weights/s**, about 2.3–2.4 TB/s
  BF16-equivalent. With the copy bandwidth it would be 1.5e12.
- **Crossover.** Time per layer stays within 7% of batch 1 up to batch 128. It is +19% at batch 256 and about 1.8x at
  512. `F / BW` = 700e12 / 2.4e12 ~ 290. So the GEMM is memory-bound for B <= ~128–256 and compute-bound from ~512.

### Decode rate when the output never reaches HBM (layers 0–3, `-s 32`, 16-warp blocks)

Rates are in GB/s of BF16-equivalent output (weights/s = GB/s / 2 x 1e9). All SMs, one block per work item.

| tensor set | coded size | `cmxg_decode` | probe store | **probe reg** | probe smem | probe gemv |
|---|---:|---:|---:|---:|---:|---:|
| Llama-3.1-8B, alone | 66.2% | 566 | 597 | **663** | 557 | 550 |
| Llama-3.1-8B-Instruct, given the base | 37.5% | 283 | 284 | **289** | 175 | 269 |
| Qwen3-14B, alone | 69.4% | 573 | 604 | **672** | 565 | 562 |
| Qwen3-14B, given Qwen3-14B-Base | 44.7% | 273 | 274 | **279** | 166 | 260 |

How the probe columns were checked, and what to keep in mind:
- **Checks.** The register and shared-memory checksums equal the checksum of `cmxg_decode`'s output in every case.
  "store" writes the same bytes as `cmxg_decode`, and there were no decoder error bits.
- **The 4-layer sizes are not whole-model sizes.** Layers 0–3 of Qwen3-14B code to 69.4%; the whole model codes to
  66.4%.
- **The shared-memory variant given the base runs 1 block per SM instead of 2.** Its extra 8 KiB of tiles costs an
  occupancy step, which is why it falls to 175.

### Part of the SMs (step iii: persistent blocks on SMs with `%smid < n`)

GB/s BF16-equivalent; the probe's "reg" mode, with "store" in brackets.

| SMs used | 8 | 16 | 33 | 66 | 99 | 132 |
|---|---:|---:|---:|---:|---:|---:|
| Llama alone | 42 (40) | 85 (79) | 173 (161) | 341 (314) | 498 (464) | 665 (597) |
| Qwen alone | 42 (39) | 84 (78) | 173 (160) | 343 (313) | 515 (471) | 669 (604) |
| Llama given the base | 18 (18) | 36 (36) | 75 (74) | 149 (147) | 220 (217) | 287 (284) |
| Qwen given the base | 17 (17) | 35 (35) | 71 (71) | 141 (141) | 213 (209) | 279 (274) |

- Decode rate scales linearly with SMs: about 5.0 GB/s per SM alone (2.5e9 weights/s, 1.27 weights per clock at
  1.98 GHz) and 2.1 GB/s per SM given the base.
- It is compute-bound inside each SM, not bandwidth-bound. Removing the output stores gains only 11%.
- Any SM handed to the decoder is therefore lost to the GEMM, in proportion.

## 3. Decision: **NO-GO**

- **The decoder is 3.4–3.6x too slow.** The best in-kernel decode rate is 3.36e11 weights/s (alone, output into
  registers, all 132 SMs). The bar is 1.14–1.21e12 weights/s.
- **A real fused kernel would be slower still.** It must stage the weights in shared memory (557–565 GB/s) or do the
  GEMV work itself (550–562 GB/s): 3.9–4.3x short.
- **Given the base it is 8x short**, and it reads the base's BF16 weights anyway, so its traffic exceeds BF16's.
- **Fused against plain BF16, per layer** (from the tables above):
  - Optimistic bound, `max(r·t_bf16(1), W / R_dec, t_bf16(B))` with the "reg" rate: 3.4x slower than BF16 at batch
    1–64 for Llama, 3.5–3.6x for Qwen; 2.9–3.0x at 256; 1.8–1.9x at 512.
  - It reaches parity only at **batch ~1024**, where the GEMM is compute-bound.
  - Even that assumes the decode runs on all SMs at once with a GEMM that is itself using every SM at 680 TFLOPS. In
    the serial model the fused kernel is still 1.7x slower at 1024 and 1.2x slower at 4096.
  - So at the batch sizes where serving happens (decode steps at B <= 256), a fused rANS kernel cannot beat BF16, or
    even match it.
- **Instruction budget (estimate).** At 1.27 weights per SM-clock the decoder spends up to about 100 issue slots
  (thread-instructions) per weight. Break-even at 1.2e12 weights/s needs 4.6 weights per SM-clock, about 28
  thread-instructions per weight, with the GEMM given nothing. rANS with 32 interleaved states needs, per weight:
  - a table lookup,
  - a multiply-add,
  - a renormalisation ballot,
  - the raw-bit extraction.

  No tuning of this code family closes a 3.6x gap.

### What would be needed (estimates, not measured)

- **Rate.** In-kernel decode of at least ~1.2e12 weights/s, about 2.4 TB/s BF16-equivalent, using only the share of
  the SMs that a memory-bound GEMM leaves idle. That means a few instructions per weight.
- **Code family.** That is in reach of fixed-length or LUT-based exponent codes, which have no serial state chain and
  decode several weights per instruction from bitmaps and small tables. ZipServ (ASPLOS'26) is of this kind, at about
  71–72% size; so is the ISCA'26 near-Shannon hardware-friendly exponent coding.
- **Size cost against our 66.4%.** About +5–6 points, i.e. 8–9% more bytes.
  - The small-batch speedup ceiling drops from `1 / 0.664 = 1.51x` to about `1 / 0.715 = 1.40x`.
  - Reaching that ceiling would need about `BW / (2 · 0.715) ~ 1.7e12` weights/s.
- **Where such a kernel could pay.** If it decoded at >= 1.2e12 weights/s it could at least match BF16 at every
  memory-bound batch (B <= ~128–256), and beat it by up to ~1.4x at batch 1–64. From B ~ 512 the GEMM is
  compute-bound and the gain goes to zero.
- **Where cmx stays.** cmx's own rANS stays the better choice for storage and capacity: 66.4% coded alone, or 37–45%
  given a base, decoded per layer before the GEMM.
