#!/usr/bin/env python3
"""Decode speed into GPU memory by sub-stream size and by how much is decoded at once, against DFloat11's decoder and
against copying the same bytes from pinned host memory (what running with the weights offloaded to the CPU pays).

    decode_sweep.py --model MODEL_DIR --arc S=ARC_DIR [--arc S=ARC_DIR ...] [--ref-arc S=ARC_DIR --ref-dir REFS_DIR]
                    [--df11 DF11_DIR] --out RES.json

ARC_DIR holds one archive per shard of MODEL_DIR (cmx c SHARD ARC/SHARD.cmx -s S).  With --ref-arc, the archives were
made given a reference: REFS_DIR/<archive name without .cmx>.ref is the reference each was made given.  For each
archive set: its size, and the decode speed (decoded GB/s, CUDA events, median of --reps) of single matrices, of one
transformer layer, of 2 and 4 layers decoded together, and of every layer once (one forward pass).
"""
import argparse, glob, json, os, re, statistics, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import cmx_torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--arc", action="append", default=[])
ap.add_argument("--ref-arc", action="append", default=[]); ap.add_argument("--ref-dir")
ap.add_argument("--df11"); ap.add_argument("--reps", type=int, default=10); ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = torch.device("cuda")
res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "sets": [], "pinned_copy": [], "df11": None}
def save(): json.dump(res, open(a.out, "w"), indent=1)
orig = sum(os.path.getsize(f) for f in glob.glob(os.path.join(a.model, "*.safetensors")))
res["orig_bytes"] = orig

def timed(fn, reps):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); ts = []
    fn(); torch.cuda.synchronize()
    for _ in range(reps):
        e0.record(); fn(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / 1e3)
    return statistics.median(ts)

LAYER = re.compile(r"^model\.layers\.(\d+)\.")
def sweep(label, s_kib, arc_dir, refs=None):
    paths = sorted(glob.glob(os.path.join(arc_dir, "*.cmx")))
    archives = []
    for p in paths:
        ref = None
        if refs is not None:
            rb = open(os.path.join(refs, os.path.basename(p)[:-4] + ".ref"), "rb").read()
            ref = torch.zeros(len(rb) + 16, dtype=torch.uint8, device=dev); ref[:len(rb)].copy_(torch.frombuffer(bytearray(rb), dtype=torch.uint8))
        archives.append(cmx_torch.Archive(p, dev, ref))
    where = {n: arc for arc in archives for n in arc.tensors}
    layers = {}
    for n in where:
        m = LAYER.match(n)
        if m: layers.setdefault(int(m.group(1)), []).append(n)
    nl = max(layers) + 1
    r = {"label": label, "sub_stream_kib": s_kib, "given_ref": refs is not None,
         "archive_bytes": sum(os.path.getsize(p) for p in paths), "layers": nl}
    r["pct"] = 100 * r["archive_bytes"] / orig if refs is None else None
    buf = torch.empty(6 << 30, dtype=torch.uint8, device=dev)
    def rate(names, reps=a.reps):
        g = cmx_torch.Group([(where[n], n) for n in names])
        if g.size > buf.numel(): return None
        t = timed(lambda: g.decode(buf), reps); e = g.errors()
        return {"bytes": g.size, "s": t, "gbps": g.size / t / 1e9, "errors": e}
    # single matrices of layer nl // 2, and the embedding and output head
    mid = sorted(layers[nl // 2]); mats = {}
    for n in mid + [x for x in ("model.embed_tokens.weight", "lm_head.weight") if x in where]:
        dt, shape, b, e = where[n].tensors[n]
        if dt == "BF16" and e - b >= 1 << 20: mats[n.split(".", 3)[-1] if n in mid else n] = rate([n])
    r["matrices"] = mats
    for k in (1, 2, 4):
        rs = [rate([n for l in range(i, i + k) for n in layers[l]]) for i in range(0, nl - k + 1, max(k, nl // 8))]
        rs = [x for x in rs if x]
        if not rs: continue
        r[f"layers_{k}"] = {"bytes": statistics.median(x["bytes"] for x in rs), "gbps": statistics.median(x["gbps"] for x in rs),
                           "s": statistics.median(x["s"] for x in rs), "errors": max(x["errors"] for x in rs)}
    gs = [cmx_torch.Group([(where[n], n) for n in layers[l]]) for l in range(nl)]
    total = sum(g.size for g in gs)
    def every():
        for g in gs: g.decode(buf)
    t = timed(every, max(3, a.reps // 2))
    r["pass"] = {"bytes": total, "s": t, "gbps": total / t / 1e9, "errors": max(g.errors() for g in gs)}
    print(json.dumps(r), flush=True); res["sets"].append(r); save()
    del buf, gs, archives; torch.cuda.empty_cache()

for spec in a.arc:
    s, d = spec.split("=", 1); sweep(f"alone_s{s}", int(s), d)
for spec in a.ref_arc:
    s, d = spec.split("=", 1); sweep(f"ref_s{s}", int(s), d, a.ref_dir)

# copying the same bytes from pinned host memory (weights offloaded to the CPU)
for mb in (16, 64, 256, 660, 1556):
    n = mb << 20; h = torch.empty(n, dtype=torch.uint8, pin_memory=True); d = torch.empty(n, dtype=torch.uint8, device=dev)
    t = timed(lambda: d.copy_(h, non_blocking=True), a.reps)
    res["pinned_copy"].append({"bytes": n, "s": t, "gbps": n / t / 1e9}); del h, d
save()

# DFloat11: its own pre-hooks (each decodes one compressed module: a transformer block, the embedding, the head)
if a.df11:
    try:
        from dfloat11 import DFloat11Model
        m = DFloat11Model.from_pretrained(a.df11, device="cuda"); out = []
        for name, mod in m.named_modules():
            if not hasattr(mod, "encoded_exponent") or not mod._forward_pre_hooks: continue
            hooks = list(mod._forward_pre_hooks.values())
            n = int(mod.sign_mantissa.numel()) * 2           # decoded bytes: one bfloat16 per sign-and-mantissa byte
            t = timed(lambda: [h(mod, ()) for h in hooks], a.reps)
            out.append({"module": name, "bytes": n, "s": t, "gbps": n / t / 1e9})
        lay = [x for x in out if LAYER.match(x["module"] + ".")]
        res["df11"] = {"modules": out, "layer_median_gbps": statistics.median(x["gbps"] for x in lay) if lay else None,
                       "pass_s": sum(x["s"] for x in lay), "pass_bytes": sum(x["bytes"] for x in lay)}
        res["df11"]["pass_gbps"] = res["df11"]["pass_bytes"] / res["df11"]["pass_s"] / 1e9 if lay else None
    except Exception as e:
        res["df11"] = {"error": repr(e)[:500]}
save(); print("done", flush=True)
