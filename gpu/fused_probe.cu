/* Probe: how fast can the BFR8 decoder produce weights when they never reach HBM?  For the go/no-go on decoding
 * cmx weights inside a matrix multiply (bench/fused_bound.py, bench/results/fused-bound-h100/README.md).
 *
 * This file includes bf16ref_gpu.cu unchanged (its DecPlan parses the archive, as for cmxg_decode) and adds copies
 * of the decode loops of dec3_alone and dec3_ref (gpu/kernels.cuh), with the store of each decoded weight to the
 * output replaced by MODE:
 *   0 REG    the weight goes into a register checksum: acc += w * (i | 1), i its u16 index in the output buffer
 *   1 SMEM   the weight is stored to a per-warp tile in shared memory (256 weights, as a fused kernel would stage
 *            them for the tensor cores); each full tile is read back as one uint4 per lane into the same checksum
 *   2 GEMV   the weight, as a float, times x[i % 4096] (x: 4096 floats, L1-resident) into a float accumulator:
 *            a cost proxy of a batch-1 fused GEMV (timing only: the float sum is not checked)
 *   3 STORE  the weight is stored to the output, as dec3_* do (to check that this copy decodes as fast as they do)
 * Modes 0 and 1 give a checksum that must equal cmxp_checksum of the buffer cmxg_decode writes (sums mod 2^32).
 *
 * nsm = 0: one thread block per work item (as dec3_*).  nsm > 0: persistent thread blocks; blocks on SMs whose
 * %smid >= nsm exit at once, the others take work items from a counter, so the decode runs on nsm SMs only.
 *
 * Built as libcmxprobe.so (nvcc -O3 -std=c++17 -arch=sm_90 -Xcompiler -fPIC -shared -o libcmxprobe.so
 * gpu/fused_probe.cu), which also exports the cmxg_* functions, so python/cmx_torch.py can use it as its library
 * (CMX_GPU_LIB).  With -DBFR_GPU_EMU it builds for the CPU emulator (tests/fused_probe_emu.py). */
#include "../bf16ref_gpu.cu"

namespace {
#ifdef BFR_GPU_EMU
inline u32 p_smid() { return 0; }
inline float p_u2f(u32 u) { float f; memcpy(&f, &u, 4); return f; }
inline u32 p_f2u(float f) { u32 u; memcpy(&u, &f, 4); return u; }
#else
__device__ __forceinline__ u32 p_smid() { u32 r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ __forceinline__ float p_u2f(u32 u) { return __uint_as_float(u); }
__device__ __forceinline__ u32 p_f2u(float f) { return __float_as_uint(f); }
#endif
#define PTILE 256                          /* weights per warp tile (MODE 1) */

/* what happens to decoded weight o (0 when the lane is inactive) at output index idx, step k0 of m */
template <int MODE>
__device__ __forceinline__ void emit(u32 o, bool act, u32 k0, u32 m, u32 idx, u16 *op, u16 *tile, int lane, u32 &acc, float &accf,
                                     const float *__restrict__ xv) {
    if (MODE == 0) acc += o * (idx | 1u);
    else if (MODE == 1) {
        u32 st = (k0 >> 5) & (PTILE / 32 - 1);
        tile[st * 32 + lane] = (u16)o;
        if (st == PTILE / 32 - 1 || k0 + 32 >= m) {                          // warp-uniform
            __syncwarp();
            u32 nf = (st + 1) * 32, tb = idx - (u32)lane - st * 32;           // output index of the tile's first weight
            uint4 q = ((const uint4 *)tile)[lane]; u32 w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int j = 0; j < 8; j++) {
                u32 e = (u32)lane * 8 + j;
                if (e < nf) acc += ((w[j >> 1] >> (16 * (j & 1))) & 0xFFFF) * ((tb + e) | 1u);
            }
            __syncwarp();
        }
    } else if (MODE == 2) accf += p_u2f(o << 16) * __ldg(&xv[idx & 4095]);
    else if (act) op[k0] = (u16)o;
}

/* the block's next work item: false when there is none.  iter counts the items this block has taken. */
__device__ __forceinline__ bool next_item(u32 nsm, u32 *ctr, u32 nit, u32 iter, u32 *smmask, u32 *item_s, u32 &item) {
    if (!nsm) { item = blockIdx.x; return iter == 0; }
    __syncthreads();                                    // every warp is done with the previous item's table
    if (threadIdx.x == 0) {
        *item_s = atomicAdd(ctr, 1u);
        if (iter == 0 && *item_s < nit) { u32 id = p_smid(); atomicOr(&smmask[(id >> 5) & 7], 1u << (id & 31)); }
    }
    __syncthreads();
    item = *item_s; return item < nit;
}

__device__ __forceinline__ void finish(u32 acc, float accf, int mode, u32 *sum) {
    u32 v = mode == 2 ? p_f2u(accf) : acc;
    for (int d = 16; d >= 1; d >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, d);
    if ((threadIdx.x & 31) == 0 && mode != 3) atomicAdd(sum, v);
}

/* dec3_alone with MODE */
template <int MODE>
__global__ void probe_alone(const u8 *__restrict__ arc, u64 alen, const u32 *it_blk, const u32 *it_s0, const u32 *it_cnt, u32 nit,
        const u32 *__restrict__ t1, const u32 *__restrict__ t2, const u16 *__restrict__ rawmap,
        const u64 *d_wb, const u64 *d_we, const u32 *d_m, const u64 *d_out, const u64 *d_raw, u16 *__restrict__ out, u32 *err,
        u32 nsm, u32 *ctr, u32 *sum, u32 *smmask, const float *__restrict__ xv) {
    DSMEM(u64, smq);
    __shared__ u32 item_s;
    u32 *t1_s = (u32 *)smq, *t2_s = t1_s + PTOT; u16 *rm_s = (u16 *)(t2_s + NSA);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarp = blockDim.x >> 5; u32 lt = lanemask_lt();
    u64 *rings = smq + SMA3 / 8, *wr = rings + (u64)warp * 2 * RQ;
    u16 *tile = (u16 *)(rings + (u64)nwarp * 2 * RQ) + warp * PTILE;
    if (nsm && p_smid() >= nsm) return;                                     // block-uniform
    u32 acc = 0, item; float accf = 0;
    for (u32 iter = 0; next_item(nsm, ctr, nit, iter, smmask, &item_s, item); iter++) {
        u32 blk = it_blk[item], s0 = it_s0[item], cnt = it_cnt[item];
        {
            const uint4 *a = (const uint4 *)(t1 + (u64)blk * PTOT), *b = (const uint4 *)(t2 + (u64)blk * NSA);
            for (int k = threadIdx.x; k < PTOT / 4; k += blockDim.x) ((uint4 *)t1_s)[k] = a[k];
            for (int k = threadIdx.x; k < NSA / 4; k += blockDim.x) ((uint4 *)t2_s)[k] = b[k];
            if (threadIdx.x < 32) rm_s[threadIdx.x] = rawmap[blk * 32 + threadIdx.x];
        }
        __syncthreads();
        for (u32 si = warp; si < cnt; si += nwarp) {
            Ring W, Rr; u32 s = s0 + si;
            u32 m = d_m[s]; u64 wb = d_wb[s], we = d_we[s], rb = d_raw[s];
            u32 pw = W.init(arc, alen, wb, wr, lane), pe = pw + (u32)(we - wb);
            u32 x = W.u16at(pw + 4 * lane) | (W.u16at(pw + 4 * lane + 2) << 16); pw += 128; W.adv(pw, lane);
            u32 pr = Rr.init(arc, alen, rb >> 3, wr + RQ, lane) * 8 + (u32)(rb & 7);
            u16 *op = out + d_out[s] + lane; u32 ob = (u32)d_out[s] + (u32)lane;
            for (u32 k0 = 0; k0 < m; k0 += 32) {
                bool act = k0 + lane < m; u32 y = 0, v = 0, r5 = 0;
                if (act) {
                    u32 sl = x & PM, e1 = t1_s[sl], e2 = t2_s[e1 >> 14];
                    y = ((e2 >> 16) + 1) * (x >> PB) + (e1 & 0x3FFF); v = e2 & 0xFFFF;
                    r5 = Rr.bits(pr + 5 * lane, 5);
                }
                bool need = act && y < RL;
                u32 bal = __ballot_sync(0xFFFFFFFFu, need);
                if (need) y = (y << 16) | W.u16at(pw + 2 * __popc(bal & lt));
                pw += 2 * __popc(bal);
                if (act) x = y;
                emit<MODE>(act ? (v | rm_s[r5]) : 0u, act, k0, m, ob + k0, op, tile, lane, acc, accf, xv);
                pr += 160;
                W.adv(pw, lane); Rr.adv(pr >> 3, lane);
            }
            if (x != RL || pw != pe) atomicOr(err, 8u);
        }
    }
    finish(acc, accf, MODE, sum);
}

/* dec3_ref_w with MODE */
template <int MODE, bool SH>
__device__ __forceinline__ void probe_ref_w(const u8 *img, u32 ntot, const u8 *__restrict__ arc, u64 alen, const u8 *b8, u64 blen, u32 s,
        u64 *wr, u16 *tile, int lane, u32 lt, const u64 *d_wb, const u64 *d_we, const u32 *d_m, const u64 *d_out, const u64 *d_raw,
        const u64 *d_base, u16 *__restrict__ out, u32 *err, u32 &acc, float &accf, const float *__restrict__ xv) {
    const u32 *cb = (const u32 *)img; const u64 *E = (const u64 *)(img + CB3);
    const u16 *CUM = (const u16 *)(img + CB3 + 8 * ntot); const u8 *SB = img + CB3 + 10 * ntot;
    Ring W, Rr, B;
    u32 m = d_m[s]; u64 wb = d_wb[s], we = d_we[s], rb = d_raw[s];
    u32 pw = W.init(arc, alen, wb, wr, lane), pe = pw + (u32)(we - wb);
    u32 x = W.u16at(pw + 4 * lane) | (W.u16at(pw + 4 * lane + 2) << 16); pw += 128; W.adv(pw, lane);
    u32 pr = Rr.init(arc, alen, rb >> 3, wr + RQ, lane) * 8 + (u32)(rb & 7);
    u32 pb = B.init(b8, blen, 2 * d_base[s], wr + 2 * RQ, lane);
    u16 *op = out + d_out[s] + lane; u32 ob = (u32)d_out[s] + (u32)lane;
    for (u32 k0 = 0; k0 < m; k0 += 32) {
        bool act = k0 + lane < m; u32 y = 0, k = 0, A = 0, bb = B.u16at(pb + 2 * lane);
        if (act) {
            u32 sl = x & PMR;
            u32 c = cb[(bb >> 7) & 0xFF], j = (c & 0xFFFFFF) + SB[((c >> 24) << 8) | (sl >> 5)];
            while (CUM[j + 1] <= sl) j++;
            u64 e = E[j];
            y = (u32)((e >> 16) & 0xFFFF) * (x >> PBR) + sl - (u32)(e & 0xFFFF);
            k = (u32)(e >> 48) & 15; A = (u32)(e >> 32) & 0xFFFF;
        }
        bool need = act && y < RL;
        u32 bal = __ballot_sync(0xFFFFFFFFu, need);
        if (need) y = (y << 16) | W.u16at(pw + 2 * __popc(bal & lt));
        pw += 2 * __popc(bal);
        u32 b0 = __ballot_sync(0xFFFFFFFFu, k & 1), b1 = __ballot_sync(0xFFFFFFFFu, k & 2), b2 = __ballot_sync(0xFFFFFFFFu, k & 4),
            b3 = __ballot_sync(0xFFFFFFFFu, k & 8);
        u32 ex = __popc(b0 & lt) + 2 * __popc(b1 & lt) + 4 * __popc(b2 & lt) + 8 * __popc(b3 & lt);
        u32 tot = __popc(b0) + 2 * __popc(b1) + 4 * __popc(b2) + 8 * __popc(b3);
        u32 o = 0;
        if (act) { x = y; u32 rv = k ? Rr.bits(pr + ex, k) : 0; o = (bb + A + rv) & 0xFFFF; }
        emit<MODE>(o, act, k0, m, ob + k0, op, tile, lane, acc, accf, xv);
        pr += tot; pb += 64;
        W.adv(pw, lane); Rr.adv(pr >> 3, lane); B.adv(pb, lane);
    }
    if (x != RL || pw != pe) atomicOr(err, 64u);
}

template <int MODE>
__global__ void probe_ref(const u8 *__restrict__ arc, u64 alen, const u32 *it_blk, const u32 *it_s0, const u32 *it_cnt, u32 nit,
        const u8 *__restrict__ tab, const u64 *tofs, const u64 *tsz, const u32 *tnt, u32 smt, const u16 *__restrict__ bref, u64 blen,
        const u64 *d_wb, const u64 *d_we, const u32 *d_m, const u64 *d_out, const u64 *d_raw, const u64 *d_base, u16 *__restrict__ out, u32 *err,
        u32 nsm, u32 *ctr, u32 *sum, u32 *smmask, const float *__restrict__ xv) {
    DSMEM(u64, smq);
    __shared__ u32 item_s;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarp = blockDim.x >> 5; u32 lt = lanemask_lt();
    u64 *wr = smq + smt / 8 + (u64)warp * 3 * RQ;
    u16 *tile = (u16 *)(smq + smt / 8 + (u64)nwarp * 3 * RQ) + warp * PTILE;
    const u8 *b8 = (const u8 *)bref;
    if (nsm && p_smid() >= nsm) return;
    u32 acc = 0, item; float accf = 0;
    for (u32 iter = 0; next_item(nsm, ctr, nit, iter, smmask, &item_s, item); iter++) {
        u32 blk = it_blk[item], s0 = it_s0[item], cnt = it_cnt[item], nt = tnt[blk];
        u64 sz = tsz[blk]; const u8 *g = tab + tofs[blk]; bool sh = sz <= smt;
        if (sh) for (u32 k = threadIdx.x; k < sz / 16; k += blockDim.x) ((uint4 *)smq)[k] = ((const uint4 *)g)[k];
        __syncthreads();
        for (u32 si = warp; si < cnt; si += nwarp) {
            if (sh) probe_ref_w<MODE, true>((const u8 *)smq, nt, arc, alen, b8, blen, s0 + si, wr, tile, lane, lt, d_wb, d_we, d_m, d_out, d_raw, d_base, out, err, acc, accf, xv);
            else probe_ref_w<MODE, false>(g, nt, arc, alen, b8, blen, s0 + si, wr, tile, lane, lt, d_wb, d_we, d_m, d_out, d_raw, d_base, out, err, acc, accf, xv);
        }
    }
    finish(acc, accf, MODE, sum);
}

/* the reference checksum of a decoded buffer: sum of w[i] * (i | 1) mod 2^32 */
__global__ void probe_cksum(const u16 *__restrict__ b, u64 n, u32 nthr, u32 *sum) {
    u32 acc = 0;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += nthr) acc += (u32)b[i] * ((u32)i | 1u);
    for (int d = 16; d >= 1; d >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, d);
    if ((threadIdx.x & 31) == 0) atomicAdd(sum, acc);
}

struct ProbeState { DA<u32> sum, ctr, mask; DA<float> xv; ProbeState() : sum(1, true), ctr(1, true), mask(8, true), xv(4096, true) {} };
ProbeState &pst() { static ProbeState s; return s; }

template <int MODE> void *alone_fn() { return (void *)probe_alone<MODE>; }
template <int MODE> void *ref_fn() { return (void *)probe_ref<MODE>; }
void *probe_fn(int which, int mode) {
    switch (mode) {
    case 0: return which ? ref_fn<0>() : alone_fn<0>();
    case 1: return which ? ref_fn<1>() : alone_fn<1>();
    case 2: return which ? ref_fn<2>() : alone_fn<2>();
    default: return which ? ref_fn<3>() : alone_fn<3>();
    }
}
size_t probe_smem(int which) { return (which ? SMT + DWARPS * 3 * 1024 : PTOT * 4 + NSA * 4 + 64 + DWARPS * 2 * 1024) + DWARPS * PTILE * 2; }

template <int MODE>
void launch(DecPlan &P, int which, u32 nsm, unsigned grid, const u8 *arc, u16 *out) {
    ProbeState &S = pst(); size_t smem = probe_smem(which); Layout &lay = P.lay;
    if (!which)
        LAUNCH(probe_alone<MODE>, grid, DWARPS * 32, smem, arc, P.arclen, lay.it_blk.p, lay.it_s0.p, lay.it_cnt.p, (u32)lay.nit,
               P.t1.p, P.t2.p, P.rawmap.p, P.d_wb.p, P.d_we.p, P.d_m.p, P.d_out.p, P.d_raw.p, out, P.err.p, nsm, S.ctr.p, S.sum.p, S.mask.p, S.xv.p);
    else
        LAUNCH(probe_ref<MODE>, grid, DWARPS * 32, smem, arc, P.arclen, lay.it_blk.p, lay.it_s0.p, lay.it_cnt.p, (u32)lay.nit,
               P.tab.p, P.tofs.p, P.tsz.p, P.tnt.p, SMT, P.b16, P.b16bytes, P.d_wb.p, P.d_we.p, P.d_m.p, P.d_out.p, P.d_raw.p, P.d_base.p,
               out, P.err.p, nsm, S.ctr.p, S.sum.p, S.mask.p, S.xv.p);
}
}  // namespace

extern "C" {
/* weights (u16) the group's plan `which` (0: segments coded alone, 1: given the reference) decodes; 0 if it has none */
uint64_t cmxp_weights(cmxg_group *g, int which) { return g->p[which] ? g->p[which]->lay.N : 0; }
/* thread blocks of the probe kernel per SM (occupancy) */
int cmxp_occupancy(int which, int mode) {
#ifdef BFR_GPU_EMU
    (void)which; (void)mode; return 1;
#else
    void *f = probe_fn(which, mode); int n = 0; size_t smem = probe_smem(which);
    cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, f, DWARPS * 32, smem) != cudaSuccess) return -1;
    return n;
#endif
}
/* runs the probe (MODE mode) on plan `which` of group g, reading the archive at arc (NULL: where cmxg_prepare found
 * it), writing out (MODE 3 only), on stream; nsm: see the top of this file.  The checksum accumulates into the
 * probe's sum (cmxp_take_sum). */
int cmxp_probe(cmxg_group *g, int which, int mode, int nsm, const void *arc, void *out, void *stream, char *msg, size_t msglen) {
    try {
        DecPlan *P = g->p[which].get();
        if (!P) throw GpuError("the group has no segments of that kind");
        g_stream = (cudaStream_t)stream;
        const u8 *a = arc ? (const u8 *)arc : P->arc;
        unsigned grid = (unsigned)P->lay.nit;
        if (nsm > 0) {
#ifdef BFR_GPU_EMU
            grid = 2;
#else
            int dev = 0, nsms = 0; ck(cudaGetDevice(&dev), "device"); ck(cudaDeviceGetAttribute(&nsms, cudaDevAttrMultiProcessorCount, dev), "attr");
            int occ = cmxp_occupancy(which, mode); if (occ < 1) throw GpuError("occupancy");
            grid = (unsigned)(2 * nsms * occ);
            ck(cudaMemsetAsync(pst().ctr.p, 0, 4, g_stream), "memset");
#endif
#ifdef BFR_GPU_EMU
            pst().ctr.p[0] = 0;
#endif
        }
        switch (mode) {
        case 0: launch<0>(*P, which, (u32)nsm, grid, a, (u16 *)out); break;
        case 1: launch<1>(*P, which, (u32)nsm, grid, a, (u16 *)out); break;
        case 2: launch<2>(*P, which, (u32)nsm, grid, a, (u16 *)out); break;
        default: launch<3>(*P, which, (u32)nsm, grid, a, (u16 *)out); break;
        }
        g_stream = 0;
        return 0;
    } catch (const std::exception &e) { g_stream = 0; snprintf(msg, msglen, "%s", e.what()); return 1; }
}
/* adds the reference checksum of n u16 at buf to the probe's sum */
int cmxp_checksum(const void *buf, uint64_t n, void *stream, char *msg, size_t msglen) {
    try {
        g_stream = (cudaStream_t)stream;
        unsigned grid = (unsigned)std::min<u64>(4096, (n + 255) / 256);
#ifdef BFR_GPU_EMU
        grid = 1;
#endif
        LAUNCH(probe_cksum, grid, 256, 0, (const u16 *)buf, (u64)n, (u32)(grid * 256), pst().sum.p);
        g_stream = 0; return 0;
    } catch (const std::exception &e) { g_stream = 0; snprintf(msg, msglen, "%s", e.what()); return 1; }
}
/* waits for the GPU; returns the probe's sum and resets it to 0 */
uint32_t cmxp_take_sum(void) {
    try { dsync(); u32 v = pst().sum.get()[0]; dzero(pst().sum.p, 4); return v; } catch (const std::exception &) { return 0; }
}
/* waits for the GPU; the number of SMs that took work in the persistent runs since the last call, which it resets */
int cmxp_take_sms(void) {
    try { dsync(); std::vector<u32> m = pst().mask.get(); int c = 0; for (u32 x : m) c += __builtin_popcount(x); dzero(pst().mask.p, 32); return c; }
    catch (const std::exception &) { return -1; }
}
}
