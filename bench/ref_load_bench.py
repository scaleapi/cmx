#!/usr/bin/env python3
"""A fine-tune loaded given its base, with the base's bytes already in GPU memory (the hot-swap case): load times
with phases, decode speed given the base, and transcoding to plain bfloat16 from pinned host memory.

    ref_load_bench.py --base BASE_DIR --ft FT_DIR --arc ARC_DIR --out RES.json [--reps 3]

ARC_DIR holds the fine-tune's archives made given the base, one per base shard and named like it (bench/reshard_like.py
writes the fine-tune in the base's sharding).  FT_DIR (that resharded fine-tune) gives the config and the reference
logits.  Measures, each --reps times:
  load: load_model(..., refs=the base's bytes on the GPU) from the archive files (page cache warm), verify on and
        off, with its phases (cmx_torch.PHASES);
  decode pass: every group decoded once into its buffer (what transcoding decodes), CUDA events, bfloat16 GB/s;
  transcode: the compressed bytes in pinned host memory (offload()), then activate() (host to GPU) and materialize()
        (decode into a bfloat16 copy), timed apart and together; GB/s of bfloat16 produced.
Plus the logits of a fixed batch against the plain fine-tune's (load_plain), which must be identical."""
import argparse, glob, json, os, statistics, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import cmx_torch
ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--ft", required=True); ap.add_argument("--arc", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--label", default="ref_load")
ap.add_argument("--device", default="cuda")                 # cpu: a smoke test with the emulator library
a = ap.parse_args()
dev = torch.device(a.device); CUDA = dev.type == "cuda"
def sync():
    if CUDA: torch.cuda.synchronize()
def empty():
    if CUDA: torch.cuda.empty_cache()
res = {"label": a.label, "gpu": torch.cuda.get_device_name(0) if CUDA else "cpu", "torch": torch.__version__}
def save(): json.dump(res, open(a.out, "w"), indent=1)
arcs = sorted(glob.glob(os.path.join(a.arc, "*.cmx")))
res["archive_bytes"] = sum(os.path.getsize(p) for p in arcs)
res["ft_bytes"] = sum(os.path.getsize(p) for p in glob.glob(os.path.join(a.ft, "*.safetensors")))
sync(); t = time.time()
base = {os.path.basename(p)[:-len(".safetensors")]: cmx_torch.upload_file(p, dev) for p in sorted(glob.glob(os.path.join(a.base, "*.safetensors")))}
sync(); res["base_upload_s"] = time.time() - t
refs = {p: base[os.path.basename(p)[:-4]] for p in arcs if os.path.basename(p)[:-4] in base}
res["archives_given_base"] = len(refs); res["archives"] = len(arcs)

g = torch.Generator().manual_seed(0)
import transformers
from transformers import AutoConfig
vocab = AutoConfig.from_pretrained(a.ft).vocab_size
x = torch.randint(0, vocab, (4, 64), generator=g).to(dev)
def sha(t):
    import hashlib; return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]
plain = cmx_torch.load_plain(a.ft, {p: cmx_torch.upload_file(p, dev) for p in sorted(glob.glob(os.path.join(a.ft, "*.safetensors")))}, dev)
with torch.no_grad(): res["plain_logits_sha"] = sha(plain(x).logits)
del plain; empty()

res["loads"] = []
for verify in (True, False):
    for _ in range(a.reps):
        cmx_torch.PHASES = {}; sync(); t = time.time()
        m = cmx_torch.load_model(a.ft, arcs, device=dev, refs=refs, verify=verify)
        sync(); s = time.time() - t; ph = dict(cmx_torch.PHASES); cmx_torch.PHASES = None
        ph["other"] = s - sum(ph.values())
        res["loads"].append({"verify": verify, "load_s": s, "phases": ph}); save()
        del m; empty()

m = cmx_torch.load_model(a.ft, arcs, device=dev, refs=refs)
with torch.no_grad(): res["cmx_logits_sha"] = sha(m(x).logits)
res["logits_equal"] = res["cmx_logits_sha"] == res["plain_logits_sha"]
cm = m.cmx; size = sum(gr.size for gr in cm.groups) + sum(t.numel() for _, t in cm.resident)
res["bf16_bytes_decoded"] = size; res["compressed_bytes"] = cm.compressed_bytes()
passes = []
for gr in cm.groups: gr.decode(cm.buffer(gr))
for _ in range(max(5, a.reps) if CUDA else 1):
    if CUDA: e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); e0.record()
    else: t = time.perf_counter()
    for gr in cm.groups: gr.decode(cm.buffer(gr))
    if CUDA: e1.record(); sync(); passes.append(e0.elapsed_time(e1) / 1e3)
    else: passes.append(time.perf_counter() - t)
dec = sum(gr.size for gr in cm.groups)
res.update(decode_pass_s=statistics.median(passes), decode_pass_gbps=dec / statistics.median(passes) / 1e9,
           decode_pass_gbps_all=[dec / p / 1e9 for p in passes], decode_errors=cm.errors())
cm.reset(); save()
res["transcode"] = []
cm.offload(); empty()
for _ in range(a.reps):
    sync(); t = time.time(); cm.activate(); sync(); h2d = time.time() - t
    t = time.time(); cm.materialize(free_compressed=True); sync(); dec_s = time.time() - t
    res["transcode"].append({"h2d_s": h2d, "decode_s": dec_s, "total_s": h2d + dec_s,
                             "h2d_gbps": res["compressed_bytes"] / h2d / 1e9, "bf16_gbps": dec / (h2d + dec_s) / 1e9})
    with torch.no_grad(): ok = sha(m(x).logits) == res["plain_logits_sha"]
    res["transcode"][-1]["logits_equal"] = ok
    cm.dematerialize(); cm.offload(); empty(); save()
tot = sorted(r["bf16_gbps"] for r in res["transcode"])
res["transcode_bf16_gbps_median"] = statistics.median(tot); res["transcode_bf16_gbps_range"] = [tot[0], tot[-1]]
res["done"] = True; save()
print(json.dumps({k: res[k] for k in ("logits_equal", "decode_pass_gbps", "transcode_bf16_gbps_median", "archive_bytes", "ft_bytes")}))
