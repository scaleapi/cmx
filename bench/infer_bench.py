#!/usr/bin/env python3
"""Inference from compressed weights on one GPU: a model as transformers loads it (plain bfloat16), from its cmx
archives (python/cmx_torch.py), or from DFloat11's (the dfloat11 package).  One mode per process, so that each one's
memory is measured alone.

    infer_bench.py --mode plain --model MODEL_DIR --out RES.json
    infer_bench.py --mode cmx   --model MODEL_DIR --arc ARC_DIR [--group-layers G] --out RES.json
    infer_bench.py --mode df11  --model MODEL_DIR --df11 DF11_DIR --out RES.json

Measures the load time and the GPU memory the loaded model holds; for cmx, that every decoded tensor equals the
original file's, and the time to decode every layer group once (the decode cost of one forward pass); the logits of
a fixed batch (saved to RES.logits.pt, to compare between modes) and a greedy generation; and generation throughput
at several batch sizes, as DFloat11's inference.py measures it (one warm-up, then tokens x batch / the time of
generate, with the peak memory), here with greedy decoding and a fixed number of new tokens.
"""
import argparse, glob, hashlib, json, os, statistics, sys, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("plain", "cmx", "df11"), required=True)
ap.add_argument("--model", required=True); ap.add_argument("--arc"); ap.add_argument("--df11")
ap.add_argument("--group-layers", type=int, default=1)
ap.add_argument("--batches", default="1,4,16,64"); ap.add_argument("--prompt-len", type=int, default=128)
ap.add_argument("--new-tokens", type=int, default=128); ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--out", required=True); ap.add_argument("--label", default=None)
ap.add_argument("--device", default="cuda")                 # cpu: a smoke test with the emulator library
ap.add_argument("--no-tokenizer", action="store_true")     # the greedy generation from token ids (a model directory without one)
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
dev = torch.device(a.device); CUDA = dev.type == "cuda"
res = {"mode": a.mode, "label": a.label or a.mode, "gpu": torch.cuda.get_device_name(0) if CUDA else "cpu", "torch": torch.__version__}
def sync():
    if CUDA: torch.cuda.synchronize()
def reset_peak():
    if CUDA: torch.cuda.reset_peak_memory_stats()
def mem(peak=False): return (torch.cuda.max_memory_allocated() if peak else torch.cuda.memory_allocated()) if CUDA else 0
class Timer:                                                # CUDA events on the GPU, the wall clock on the CPU
    def __init__(self): self.e = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) if CUDA else None
    def start(self):
        if CUDA: self.e[0].record()
        else: self.t = time.perf_counter()
    def stop(self):
        if CUDA: self.e[1].record(); torch.cuda.synchronize(); return self.e[0].elapsed_time(self.e[1]) / 1e3
        return time.perf_counter() - self.t
def save():
    json.dump(res, open(a.out, "w"), indent=1)
def sha(t): return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]
import transformers
res["transformers"] = transformers.__version__
from transformers import AutoModelForCausalLM, AutoTokenizer
orig_bytes = sum(os.path.getsize(f) for f in glob.glob(os.path.join(a.model, "*.safetensors")))
res["orig_safetensors_bytes"] = orig_bytes

sync(); reset_peak(); t0 = time.time()
if a.mode == "plain":
    kw = {"dtype": torch.bfloat16}
    try: import accelerate; kw["device_map"] = a.device         # straight to the GPU; without accelerate, load then move
    except ImportError: pass
    try: model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    except TypeError: kw["torch_dtype"] = kw.pop("dtype"); model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    model = model.to(dev)
elif a.mode == "cmx":
    import cmx_torch
    arcs = sorted(glob.glob(os.path.join(a.arc, "*.cmx")))
    model = cmx_torch.load_model(a.model, arcs, device=dev, group_layers=a.group_layers)
    res.update(archive_bytes=sum(os.path.getsize(f) for f in arcs), group_layers=a.group_layers,
               shared_buffer_bytes=model.cmx.buf.numel(), groups=len(model.cmx.groups))
    res["archive_pct"] = 100 * res["archive_bytes"] / orig_bytes
else:
    from dfloat11 import DFloat11Model
    model = DFloat11Model.from_pretrained(a.df11, device=a.device)
    res["df11_bytes"] = sum(os.path.getsize(f) for f in glob.glob(os.path.join(a.df11, "*.safetensors")))
    res["df11_pct"] = 100 * res["df11_bytes"] / orig_bytes
model.eval(); sync()
res["load_s"] = time.time() - t0
res["weights_gpu_bytes"] = mem()
print(res, flush=True); save()

if a.mode == "cmx":
    # every decoded tensor against the original files, one shard at a time
    from safetensors import safe_open
    buf, bad, n = model.cmx.buf, 0, 0
    views = {}
    for g in model.cmx.groups: views[id(g)] = g.views(buf)
    where = {}
    for f in sorted(glob.glob(os.path.join(a.model, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys(): where[k] = f
    for g in model.cmx.groups:
        g.decode(buf)
        for k, v in views[id(g)].items():
            with safe_open(where[k], "pt", device=str(dev)) as h: bad += not torch.equal(v, h.get_tensor(k)); n += 1
    for g, t in model.cmx.resident:
        for k, v in g.views(t).items():
            with safe_open(where[k], "pt", device=str(dev)) as h: bad += not torch.equal(v, h.get_tensor(k)); n += 1
    res.update(tensors_checked=n, tensors_differing=bad, decode_errors=model.cmx.errors())
    # decode time: every group once (what one forward pass decodes), and each layer group alone
    gs = model.cmx.groups; sizes = [g.size for g in gs]
    for g in gs: g.decode(buf)
    sync(); T = Timer(); passes = []
    for _ in range(a.reps):
        T.start()
        for g in gs: g.decode(buf)
        passes.append(T.stop())
    per = []
    for g in gs:
        T.start()
        for _ in range(5): g.decode(buf)
        per.append((g.size, T.stop() / 5))
    big = [s / t / 1e9 for s, t in per if s == max(sizes)]
    lay = sorted(per)[len(per) // 2]
    res.update(decode_pass_s_best=min(passes), decode_pass_s_median=statistics.median(passes), decoded_bytes_per_pass=sum(sizes),
               decode_pass_gbps=sum(sizes) / min(passes) / 1e9, median_group_bytes=lay[0], median_group_s=lay[1],
               median_group_gbps=lay[0] / lay[1] / 1e9, largest_group_gbps=max(big) if big else None,
               decode_errors_after=model.cmx.errors())
    print({k: res[k] for k in ("tensors_checked", "tensors_differing", "decode_pass_s_best", "decode_pass_gbps", "median_group_gbps")}, flush=True)
    save()

# logits of a fixed batch, and a greedy generation from a text prompt
g = torch.Generator().manual_seed(0)
if a.no_tokenizer:
    tok = None; eos = 0
    p = {"input_ids": torch.randint(0, model.config.vocab_size, (2, 9), generator=g).to(dev)}; p["attention_mask"] = torch.ones_like(p["input_ids"])
else:
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; eos = tok.eos_token_id
    p = tok(["The three laws of thermodynamics are", "def quicksort(xs):"], return_tensors="pt", padding=True).to(dev)
x = torch.randint(0, model.config.vocab_size, (4, 64), generator=g).to(dev)
with torch.no_grad(): logits = model(x).logits
torch.save(logits.cpu(), a.out + ".logits.pt"); res["logits_sha"] = sha(logits)
out = model.generate(**p, max_new_tokens=48, do_sample=False, pad_token_id=(tok.pad_token_id if tok else None) or eos)
res["greedy_sha"] = sha(out)
if tok: res["greedy_text"] = tok.decode(out[0][p["input_ids"].shape[1]:], skip_special_tokens=True)[:200]
save()

# throughput
res["throughput"] = []
for B in [int(b) for b in a.batches.split(",")]:
    try:
        ids = torch.randint(0, model.config.vocab_size, (B, a.prompt_len), generator=g).to(dev); am = torch.ones_like(ids)
        kw = dict(attention_mask=am, do_sample=False, pad_token_id=eos)
        model.generate(ids, max_new_tokens=8, min_new_tokens=8, **kw)            # warm-up
        sync(); reset_peak(); t = time.time()
        o = model.generate(ids, max_new_tokens=a.new_tokens, min_new_tokens=a.new_tokens, **kw)
        sync(); t = time.time() - t
        new = o.shape[1] - a.prompt_len
        r = {"batch": B, "new_tokens": new, "s": t, "tok_s": B * new / t, "ms_per_step": 1e3 * t / new, "peak_bytes": mem(True)}
    except torch.cuda.OutOfMemoryError:
        r = {"batch": B, "oom": True}; torch.cuda.empty_cache()
    res["throughput"].append(r); print(r, flush=True); save()
res["done"] = True; save()
