#!/usr/bin/env python3
"""Several fine-tunes of one base model on one GPU: the base's files held once in GPU memory (the base runs from them,
and they are every fine-tune's reference), each fine-tune as its archive given the base, all sharing one buffer pool.

    multi_ft_bench.py --base BASE_DIR --ft NAME=FT_DIR=ARC_DIR [--ft ...] [--prefetch compact] --out RES.json

FT_DIR is the fine-tune in the base's sharding (bench/reshard_like.py), ARC_DIR its archives: ARC_DIR/<shard>.cmx
made with cmx c FT_DIR/<shard>.safetensors ... --ref BASE_DIR/<shard>.safetensors (extra.cmx without one).
Measures: the GPU memory held as fine-tunes are added; that each one's tensors decode bit for bit to FT_DIR's and its
logits and greedy generation equal those of the fine-tune loaded by transformers; generation throughput of each one,
and of turns between them (no reload: every fine-tune stays resident).
"""
import argparse, glob, hashlib, json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import cmx_torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--ft", action="append", required=True)
ap.add_argument("--prefetch", choices=("fast", "compact")); ap.add_argument("--batches", default="1,16")
ap.add_argument("--prompt-len", type=int, default=128); ap.add_argument("--new-tokens", type=int, default=128)
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = torch.device("cuda")
res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "prefetch": a.prefetch, "fts": []}
def save(): json.dump(res, open(a.out, "w"), indent=1)
def sha(t): return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]
def mem(): torch.cuda.synchronize(); return torch.cuda.memory_allocated()
fts = [x.split("=", 2) for x in a.ft]
g = torch.Generator().manual_seed(0)
vocab = None

from transformers import GenerationConfig
def same_gen(m):                                            # the same generation loop for every model: greedy, its own end token
    m.generation_config = GenerationConfig(eos_token_id=m.config.eos_token_id, pad_token_id=0); return m

def gen_rate(model, B, T=None):
    T = T or a.new_tokens
    ids = torch.randint(0, model.config.vocab_size, (B, a.prompt_len), generator=g).to(dev)
    kw = dict(attention_mask=torch.ones_like(ids), do_sample=False, pad_token_id=0, use_cache=True)
    model.generate(ids, max_new_tokens=T, min_new_tokens=T, **kw); torch.cuda.synchronize()   # full-length warm-up
    ts = []
    for _ in range(3):
        t = time.time(); o = model.generate(ids, max_new_tokens=T, min_new_tokens=T, **kw); torch.cuda.synchronize(); ts.append(time.time() - t)
    t = sorted(ts)[1]
    return {"batch": B, "new_tokens": o.shape[1] - a.prompt_len, "tok_s": B * (o.shape[1] - a.prompt_len) / t, "s_all": ts}

x = torch.randint(0, 32000, (4, 64), generator=g).to(dev)
p = torch.randint(0, 32000, (2, 16), generator=g).to(dev)
# the fine-tunes as transformers loads them, one at a time: their logits and greedy generations
plain = {}
for name, fd, _ in fts:
    m = same_gen(AutoModelForCausalLM.from_pretrained(fd, dtype=torch.bfloat16).to(dev).eval())     # no accelerate hooks
    with torch.no_grad(): plain[name] = {"logits_sha": sha(m(x).logits), "greedy_sha": sha(m.generate(p, max_new_tokens=32, do_sample=False, pad_token_id=0, use_cache=True))}
    plain[name]["throughput"] = [gen_rate(m, int(B)) for B in a.batches.split(",")]
    del m; torch.cuda.empty_cache()
res["plain"] = plain; save()

# the base, from its files' bytes in GPU memory
m0 = mem()
files = {f: cmx_torch.upload_file(f) for f in sorted(glob.glob(os.path.join(a.base, "*.safetensors")))}
base = same_gen(cmx_torch.load_plain(a.base, files))
res["base_bytes"] = mem() - m0
res["base_throughput"] = [gen_rate(base, int(B)) for B in a.batches.split(",")]
by_name = {os.path.basename(f)[: -len(".safetensors")]: t for f, t in files.items()}
pool = cmx_torch.BufferPool(); models = {}
for name, fd, ad in fts:
    arcs = sorted(glob.glob(os.path.join(ad, "*.cmx")))
    refs = {arc: by_name[os.path.basename(arc)[:-4]] for arc in arcs if os.path.basename(arc)[:-4] in by_name}
    before = mem()
    m = same_gen(cmx_torch.load_model(fd, arcs, refs=refs, pool=pool, prefetch=a.prefetch or False))
    models[name] = m
    r = {"name": name, "archive_bytes": sum(os.path.getsize(f) for f in arcs),
         "orig_bytes": sum(os.path.getsize(f) for f in glob.glob(os.path.join(fd, "*.safetensors"))),
         "held_bytes": m.cmx.gpu_bytes(buffers=False), "added_bytes": mem() - before, "total_bytes_now": mem() - m0,
         "pool_bytes": sum(b.numel() for b in pool.bufs.values())}
    r["archive_pct"] = 100 * r["archive_bytes"] / r["orig_bytes"]
    # every tensor against the fine-tune's files
    where = {}
    for f in glob.glob(os.path.join(fd, "*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys(): where[k] = f
    bad = n = 0
    for gr in m.cmx.groups:
        b = m.cmx.buffer(gr); gr.decode(b)
        for k, v in gr.views(b).items():
            with safe_open(where[k], "pt", device="cuda") as h: bad += not torch.equal(v, h.get_tensor(k)); n += 1
    for k, _ in m.cmx.resident:
        v = m.get_parameter(k)
        with safe_open(where[k], "pt", device="cuda") as h: bad += not torch.equal(v, h.get_tensor(k)); n += 1
    m.cmx.reset(); pool.owner = None
    with torch.no_grad():
        r.update(tensors_checked=n, tensors_differing=bad, logits_sha=sha(m(x).logits),
                 greedy_sha=sha(m.generate(p, max_new_tokens=32, do_sample=False, pad_token_id=0, use_cache=True)), decode_errors=m.cmx.errors())
    r["logits_equal_plain"] = r["logits_sha"] == plain[name]["logits_sha"]; r["greedy_equal_plain"] = r["greedy_sha"] == plain[name]["greedy_sha"]
    res["fts"].append(r); print(json.dumps(r), flush=True); save()
for r in res["fts"]:
    r["throughput"] = [gen_rate(models[r["name"]], int(B)) for B in a.batches.split(",")]; save()
# turns: each fine-tune in turn, batch 1, 32 new tokens, three rounds
ids = torch.randint(0, 32000, (1, a.prompt_len), generator=g).to(dev); kw = dict(attention_mask=torch.ones_like(ids), do_sample=False, pad_token_id=0, use_cache=True)
for name in models: models[name].generate(ids, max_new_tokens=32, min_new_tokens=32, **kw)   # warm every model
torch.cuda.synchronize(); t = time.time(); tok = 0
for _ in range(3):
    for name in models: tok += models[name].generate(ids, max_new_tokens=32, min_new_tokens=32, **kw).shape[1] - a.prompt_len
torch.cuda.synchronize()
res["turns"] = {"rounds": 3, "models": len(models), "new_tokens_each": 32, "tok_s": tok / (time.time() - t)}
res["total_bytes"] = mem() - m0
res["done"] = True; save(); print("done", flush=True)
