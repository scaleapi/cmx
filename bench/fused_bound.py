#!/usr/bin/env python3
"""Measurements for the go/no-go on decoding cmx weights inside the matrix multiply (bench/results/fused-bound-h100).

    fused_bound.py matmul --out MM.json
    fused_bound.py probe --set LABEL=ARCHIVE[=REFERENCE] [--set ...] --out PROBE.json     (CMX_GPU_LIB=libcmxprobe.so)

matmul: the HBM bandwidth (a 4 GiB device copy), and plain bfloat16 F.linear (what transformers runs) for the weight
shapes of one Llama-3.1-8B and one Qwen3-14B layer at several batch sizes: time, weight bytes/s, weights/s and
TFLOPS, per matrix and per layer (the 7 projections).  Each matrix cycles through enough copies (>= 512 MiB) that the
50 MiB L2 cannot hold them.

probe: the decode rate of gpu/fused_probe.cu (libcmxprobe.so) on real archives when the decoded weights never reach
HBM.  For each archive (all of its tensors in one group) and each kind of segment in it (coded alone, given the
reference): the checksum of every probe mode against the checksum of what cmxg_decode writes; the time and rate
(weights/s) of cmxg_decode, of the probe's modes (3 store, 0 register checksum, 1 shared-memory tiles, 2 GEMV proxy),
and of modes 0 and 3 on part of the SMs.  One warm-up per configuration, then the median of --reps.
"""
import argparse, ctypes, json, os, statistics, subprocess, sys
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=("matmul", "probe"))
ap.add_argument("--set", action="append", default=[]); ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--batches", default="1,4,16,64,128,256,512,1024,2048,4096")
ap.add_argument("--sms", default="132,99,66,33,16,8")
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = torch.device("cuda")
res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "sms": torch.cuda.get_device_properties(0).multi_processor_count}
try:
    res["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.max.sm,clocks.max.mem,memory.total,power.limit",
                                        "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
except Exception as e: res["nvidia_smi"] = repr(e)
def save(): json.dump(res, open(a.out, "w"), indent=1)

def timed(fn, reps=a.reps, inner=1):
    """one warm-up of fn, then the median over reps of the time of inner calls / inner (CUDA events)"""
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); ts = []
    for _ in range(inner): fn()
    torch.cuda.synchronize()
    for _ in range(reps):
        e0.record()
        for _ in range(inner): fn()
        e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / 1e3 / inner)
    return statistics.median(ts)

SHAPES = {   # (name, out features N, in features K) of one layer
    "llama-3.1-8b": [("q", 4096, 4096), ("k", 1024, 4096), ("v", 1024, 4096), ("o", 4096, 4096),
                     ("gate", 14336, 4096), ("up", 14336, 4096), ("down", 4096, 14336)],
    "qwen3-14b": [("q", 5120, 5120), ("k", 1024, 5120), ("v", 1024, 5120), ("o", 5120, 5120),
                  ("gate", 17408, 5120), ("up", 17408, 5120), ("down", 5120, 17408)]}

if a.what == "matmul":
    n = 4 << 30; s = torch.empty(n, dtype=torch.uint8, device=dev); d = torch.empty_like(s)
    t = timed(lambda: d.copy_(s), inner=3); res["copy"] = {"bytes": n, "s": t, "rw_gbps": 2 * n / t / 1e9}; del s, d
    x = torch.empty(n // 2, dtype=torch.bfloat16, device=dev).normal_()
    t = timed(lambda: x.sum(), inner=3); res["read_sum"] = {"bytes": n, "s": t, "gbps": n / t / 1e9}; del x
    torch.cuda.empty_cache(); save()
    batches = [int(b) for b in a.batches.split(",")]
    res["models"] = {}
    for model, shapes in SHAPES.items():
        mats = {}
        for name, N, K in shapes:
            copies = max(2, -(-(512 << 20) // (2 * N * K)))
            mats[name] = [torch.empty(N, K, dtype=torch.bfloat16, device=dev).normal_(std=0.02) for _ in range(copies)]
        W = sum(N * K for _, N, K in shapes); out = {"layer_weights": W, "batches": {}}
        for B in batches:
            xs = {K: torch.randn(B, K, dtype=torch.bfloat16, device=dev) for K in {K for _, _, K in shapes}}
            row = {"matrices": {}}
            for name, N, K in shapes:
                ws, i = mats[name], [0]
                def f():
                    F.linear(xs[K], ws[i[0] % len(ws)]); i[0] += 1
                t = timed(f, inner=20)
                row["matrices"][name] = {"s": t, "weight_gbps": 2 * N * K / t / 1e9, "tflops": 2 * B * N * K / t / 1e12}
            j = [0]
            def layer():
                for name, N, K in shapes:
                    ws = mats[name]; F.linear(xs[K], ws[j[0] % len(ws)])
                j[0] += 1
            t = timed(layer, inner=10)
            row.update({"layer_s": t, "layer_sum_s": sum(m["s"] for m in row["matrices"].values()), "weight_gbps": 2 * W / t / 1e9,
                        "weights_per_s": W / t, "tflops": 2 * B * W / t / 1e12})
            out["batches"][str(B)] = row
            print(model, B, f"{t * 1e6:.1f} us/layer {2 * W / t / 1e9:.0f} GB/s {2 * B * W / t / 1e12:.1f} TFLOPS", flush=True)
            res["models"][model] = out; save()
        del mats; torch.cuda.empty_cache()
    save(); print("done", flush=True); sys.exit(0)

# ---------------- probe ----------------
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import cmx_torch
L = cmx_torch.lib(); P, S = ctypes.c_void_p, ctypes.c_size_t
L.cmxp_weights.argtypes = [P, ctypes.c_int]; L.cmxp_weights.restype = ctypes.c_uint64
L.cmxp_occupancy.argtypes = [ctypes.c_int, ctypes.c_int]
L.cmxp_probe.argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int, P, P, P, ctypes.c_char_p, S]
L.cmxp_checksum.argtypes = [P, ctypes.c_uint64, P, ctypes.c_char_p, S]
L.cmxp_take_sum.restype = ctypes.c_uint32
MSG = ctypes.create_string_buffer(256)
def ok(r):
    if r: raise RuntimeError(MSG.value.decode())
def cksum(buf):
    L.cmxp_take_sum(); ok(L.cmxp_checksum(buf.data_ptr(), buf.numel() // 2, None, MSG, 256)); return L.cmxp_take_sum()
MODES = {0: "reg", 1: "smem", 2: "gemv", 3: "store"}
res["occupancy"] = {f"{w}_{MODES[m]}": L.cmxp_occupancy(w, m) for w in (0, 1) for m in MODES}
res["sets"] = []
sms = [int(x) for x in a.sms.split(",")]
for spec in a.set:
    label, path, *rp = spec.split("=")
    ref = None
    if rp:
        rb = open(rp[0], "rb").read()
        ref = torch.zeros(len(rb) + 16, dtype=torch.uint8, device=dev); ref[:len(rb)].copy_(torch.frombuffer(bytearray(rb), dtype=torch.uint8))
    arc = cmx_torch.Archive(path, dev, ref)
    names = list(arc.tensors)
    coded = {1: [0, 0], 2: [0, 0]}                         # kind -> [decoded bytes, coded bytes]
    for n in names:
        _, _, b, e = arc.tensors[n]
        for kind, so, ln, roff, ain, alen in arc.segments(b, e):
            if kind in coded: coded[kind][0] += ln; coded[kind][1] += alen
    g = cmx_torch.Group([(arc, n) for n in names])
    (_, gp, _, _), = g.plans
    r = {"label": label, "archive": os.path.basename(path), "archive_bytes": os.path.getsize(path), "original_bytes": arc.olen,
         "given_ref": ref is not None, "tensors": len(names), "group_bytes": g.size,
         "coded": {("alone" if k == 1 else "ref"): {"bytes": v[0], "coded_bytes": v[1], "ratio": v[1] / v[0] if v[0] else None}
                   for k, v in coded.items()}, "kinds": {}}
    buf = torch.zeros(g.size + 16, dtype=torch.uint8, device=dev)
    ok(L.cmxg_decode(gp, buf.data_ptr(), None, MSG, 256)); r["decode_errors"] = L.cmxg_errors(gp)
    want = cksum(buf); r["checksum"] = want
    kinds = [w for w in (0, 1) if L.cmxp_weights(gp, w)]
    if len(kinds) == 1:
        t = timed(lambda: ok(L.cmxg_decode(gp, buf.data_ptr(), None, MSG, 256)))
        nw = L.cmxp_weights(gp, kinds[0]); r["cmxg_decode"] = {"s": t, "weights_per_s": nw / t, "bf16_gbps": 2 * nw / t / 1e9}
    total = 0
    for w in kinds:
        nw = L.cmxp_weights(gp, w); k = {"weights": nw, "modes": {}, "sms": {}}
        b3 = torch.zeros_like(buf); ok(L.cmxp_probe(gp, w, 3, 0, None, b3.data_ptr(), None, MSG, 256)); kw = cksum(b3); total += kw
        k["checksum"] = kw; del b3
        def run(mode, nsm, out=None):
            return lambda: ok(L.cmxp_probe(gp, w, mode, nsm, None, out, None, MSG, 256))
        for mode in (3, 0, 1, 2):
            out = buf.data_ptr() if mode == 3 else None
            L.cmxp_take_sum(); run(mode, 0, out)(); got = L.cmxp_take_sum()
            t = timed(run(mode, 0, out)); L.cmxp_take_sum()
            k["modes"][MODES[mode]] = {"s": t, "weights_per_s": nw / t, "bf16_gbps": 2 * nw / t / 1e9,
                                       "checksum_ok": (got == kw) if mode in (0, 1) else None, "errors": L.cmxg_errors(gp)}
            print(label, w, MODES[mode], f"{2 * nw / t / 1e9:.0f} GB/s bf16-equivalent", k["modes"][MODES[mode]]["checksum_ok"], flush=True)
        for mode in (0, 3):
            out = buf.data_ptr() if mode == 3 else None
            for nsm in sms:
                L.cmxp_take_sms(); L.cmxp_take_sum(); run(mode, nsm, out)(); got = L.cmxp_take_sum(); used = L.cmxp_take_sms()
                t = timed(run(mode, nsm, out)); L.cmxp_take_sum()
                k["sms"][f"{MODES[mode]}_{nsm}"] = {"nsm": nsm, "sms_used": used, "s": t, "weights_per_s": nw / t, "bf16_gbps": 2 * nw / t / 1e9,
                                                    "per_sm_weights_per_s": nw / t / max(used, 1),
                                                    "checksum_ok": (got == kw) if mode == 0 else None, "errors": L.cmxg_errors(gp)}
                print(label, w, MODES[mode], "sms", nsm, used, f"{2 * nw / t / 1e9:.0f} GB/s", flush=True)
        r["kinds"]["alone" if w == 0 else "ref"] = k
    r["kinds_checksum_ok"] = total & 0xFFFFFFFF == want
    # mode 3's output, all kinds, must be cmxg_decode's
    b3 = torch.zeros_like(buf)
    for w in kinds: ok(L.cmxp_probe(gp, w, 3, 0, None, b3.data_ptr(), None, MSG, 256))
    torch.cuda.synchronize(); r["store_equal"] = bool(torch.equal(b3, buf)); del b3
    res["sets"].append(r); save(); print(json.dumps({x: r[x] for x in ("label", "kinds_checksum_ok", "store_equal", "decode_errors")}), flush=True)
    del g, arc, buf, ref; torch.cuda.empty_cache()
save(); print("done", flush=True)
