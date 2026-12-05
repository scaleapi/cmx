#!/usr/bin/env python3
"""Hot-swapping full fine-tunes of one base model on one GPU, the way adapters are swapped: a skewed stream of
requests over N fine-tunes, a fixed GPU memory budget for weights, least-recently-used eviction to pinned host
memory, and the time until a fine-tune can serve again after it is evicted.

    hotswap_bench.py --base BASE_DIR --ft NAME=FT_DIR=REF_ARC_DIR=ALONE_ARC_DIR [--ft ...] --budget-gb 56 --out RES.json

Policies (--policies, default all three):
  bf16       each fine-tune as transformers' bfloat16 weights; a miss copies its 16 GB from pinned host memory
  cmx_ref    the base held once (it counts in the budget), each fine-tune as its archive given the base (REF_ARC_DIR);
             a miss copies its compressed bytes from pinned host memory; layers decoded as they run, ahead (compact)
  cmx_alone  each fine-tune as its own archive (ALONE_ARC_DIR, no base), otherwise as cmx_ref
  cmx_transcode  the base held once, each fine-tune's archive given the base in pinned host memory; on the GPU only
             bfloat16 copies of fine-tunes (each costs its bfloat16 bytes, about 16 GB).  A miss copies the compressed
             bytes to the GPU (pcie), decodes them there once into bfloat16 (decode; CompressedModel.materialize), then
             frees the compressed copy; the fine-tune then runs as plain bfloat16, without decoding
  cmx_two_tier  as cmx_transcode, but the GPU also holds the compressed bytes of warm fine-tunes (each costs its
             compressed bytes), and bfloat16 for the hottest (a hot one costs both: its compressed bytes are kept).
             Every request makes its fine-tune hot; room is made by demoting the least recently used hot fine-tunes
             to warm first (free: no copy), then dropping the least recently used warm ones to host memory.  A warm
             fine-tune then costs one decode, a cold one a copy and a decode.  One whose bfloat16 and compressed bytes
             together exceed the room goes hot without its compressed copy (as cmx_transcode; "lean")
The swap time is reported split into its host-to-GPU copy (pcie) and GPU decode parts (bf16, cmx_ref, cmx_alone:
all copy).  For cmx_transcode and cmx_two_tier the compressed copy present during a miss is not counted in the
budget (it is in peak_bytes).
FT_DIR is the fine-tune in the base's sharding (bench/reshard_like.py).  Every request: --prompt-len random tokens,
batch 1, --new-tokens greedy tokens.  Each policy is checked once per fine-tune: its logits on a fixed batch must
equal those of the fine-tune loaded by transformers.
"""
import argparse, glob, hashlib, json, os, random, statistics, struct, sys, time
from collections import OrderedDict
import torch
import torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import cmx_torch
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--ft", action="append", required=True)
ap.add_argument("--budget-gb", type=float, default=56); ap.add_argument("--requests", type=int, default=200)
ap.add_argument("--zipf", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--prompt-len", type=int, default=128); ap.add_argument("--new-tokens", type=int, default=32)
ap.add_argument("--policies", default="bf16,cmx_ref,cmx_alone"); ap.add_argument("--out", required=True)   # policies: also cmx_transcode, cmx_two_tier
ap.add_argument("--device", default="cuda")                 # cpu: a smoke test with the emulator library
a = ap.parse_args()
CUDA = a.device != "cpu"
dev = torch.device("cuda", torch.cuda.current_device()) if CUDA else torch.device("cpu")
fts = [x.split("=", 3) for x in a.ft]; names = [f[0] for f in fts]
budget = int(a.budget_gb * 1e9)
res = {"gpu": torch.cuda.get_device_name(0) if CUDA else "cpu", "budget_bytes": budget, "fine_tunes": names, "zipf": a.zipf,
       "requests": a.requests, "new_tokens": a.new_tokens, "prompt_len": a.prompt_len, "policies": {}}
def save(): json.dump(res, open(a.out, "w"), indent=1)
def sha(t): return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]
def sync():
    if CUDA: torch.cuda.synchronize(dev)
def alloc(): return torch.cuda.memory_allocated(dev) if CUDA else 0
def same_gen(m): m.generation_config = GenerationConfig(eos_token_id=m.config.eos_token_id, pad_token_id=0); return m
g = torch.Generator().manual_seed(a.seed)
x = torch.randint(0, 32000, (2, 32), generator=g).to(dev)
ids = torch.randint(0, 32000, (1, a.prompt_len), generator=g).to(dev)
kw = dict(attention_mask=torch.ones_like(ids), do_sample=False, pad_token_id=0, use_cache=True)

# the request stream: Zipf over the fine-tunes, in a shuffled order of popularity
rng = random.Random(a.seed); order = names[:]; rng.shuffle(order)
w = [1 / (i + 1) ** a.zipf for i in range(len(order))]
stream = rng.choices(order, weights=w, k=a.requests)
res["stream_counts"] = {n: stream.count(n) for n in names}

# reference logits: each fine-tune as transformers loads it, one at a time
ref = {}
for name, fd, _, _ in fts:
    m = AutoModelForCausalLM.from_pretrained(fd, dtype=torch.bfloat16).to(dev).eval()
    with torch.no_grad(): ref[name] = sha(m(x).logits)
    del m
    if CUDA: torch.cuda.empty_cache()
save()

def shards(d): return sorted(glob.glob(os.path.join(d, "*.safetensors")))
def pinned_file(path):
    """the file's bytes and 16 zero bytes in page-locked host memory of that size (cmx_torch.pinned_empty: torch's
    pinned allocator would round each shard up to a power of two, 8 GiB for a 5 GB shard)"""
    n = os.path.getsize(path); t = cmx_torch.pinned_empty(n + 16) if CUDA else torch.empty(n + 16, dtype=torch.uint8)
    mv, got = memoryview(t[:n].numpy()), 0
    with open(path, "rb", buffering=0) as f:
        while got < n:
            k = f.readinto(mv[got:got + (1 << 30)])
            if not k: raise IOError(f"{path}: short read")
            got += k
    t[n:].zero_(); return t
def to_gpu_aligned(path, h):
    """a pinned file image to the GPU, its safetensors data section 256-byte aligned (as cmx_torch.upload_file)"""
    start = 8 + struct.unpack("<Q", h[:8].numpy().tobytes())[0]; shift = (-start) % 256
    big = torch.empty(h.numel() + shift, dtype=torch.uint8, device=dev); t = big[shift:]; t.copy_(h, non_blocking=True); return t

class BF16:
    """a fine-tune's safetensors files in pinned host memory; resident: their bytes on the GPU, the model viewing them"""
    def __init__(self, name, fd):
        self.name, self.fd = name, fd; self.host = {p: pinned_file(p) for p in shards(fd)}
        self.cost = sum(h.numel() for h in self.host.values()); self.model, self.files = None, None
    def load(self):
        self.files = {p: to_gpu_aligned(p, h) for p, h in self.host.items()}; sync()
        self.model = same_gen(cmx_torch.load_plain(self.fd, self.files, dev, model=self.model))
    def evict(self):
        for n, p in list(self.model.named_parameters(remove_duplicate=False)):    # every alias of a tied weight
            mod, attr = n.rsplit(".", 1); setattr(self.model.get_submodule(mod), attr, nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False))
        self.files = None

class CMX:
    """a fine-tune's archives (given the base, or alone); its compressed bytes in pinned host memory when evicted"""
    def __init__(self, name, fd, arc_dir, refs, pool):
        arcs = sorted(glob.glob(os.path.join(arc_dir, "*.cmx")))
        rr = {p: refs[os.path.basename(p)[:-4]] for p in arcs if refs and os.path.basename(p)[:-4] in refs}
        self.name = name; self.model = same_gen(cmx_torch.load_model(fd, arcs, device=dev, refs=rr or None, pool=pool, prefetch="compact"))
        self.cost = self.model.cmx.compressed_bytes(); self.model.cmx.offload()
        for arc in self.model.cmx.archives: arc.host = None    # read whole by Archive; the groups hold what they need
    def load(self): self.model.cmx.activate()
    def evict(self): self.model.cmx.offload()

class Transcode:
    """cmx_transcode (and the base of TwoTier): a fine-tune's archives given the base, its compressed bytes in pinned
    host memory; resident: only its bfloat16 copy on the GPU (materialized), the compressed copy freed"""
    def __init__(self, name, fd, arc_dir, refs, pool):
        arcs = sorted(glob.glob(os.path.join(arc_dir, "*.cmx")))
        rr = {p: refs[os.path.basename(p)[:-4]] for p in arcs if refs and os.path.basename(p)[:-4] in refs}
        # no decoding ahead: it never runs from its compressed bytes, so one shared buffer (the pool) is enough
        self.name = name; self.model = same_gen(cmx_torch.load_model(fd, arcs, device=dev, refs=rr or None, pool=pool))
        cm = self.model.cmx; self.comp = cm.compressed_bytes(); self.bf = sum(g.size for g in cm.groups)
        self.cost = self.bf; cm.offload(); self.split = (0.0, 0.0)
        for arc in cm.archives: arc.host = None             # the groups hold what they need: no second host copy
    def copy_in(self):
        """compressed bytes host -> GPU; seconds"""
        sync(); s = time.time(); self.model.cmx.activate(); sync(); return time.time() - s
    def decode(self, free_compressed):
        """compressed (on the GPU) -> bfloat16 buffers; seconds"""
        sync(); s = time.time()
        try: self.model.cmx.materialize(free_compressed=free_compressed)
        except torch.cuda.OutOfMemoryError:                 # cached blocks of the wrong sizes: give them back, once
            torch.cuda.empty_cache(); self.model.cmx.materialize(free_compressed=free_compressed)
        sync(); return time.time() - s
    def load(self):
        p = self.copy_in(); d = self.decode(True); self.split = (p, d)
    def evict(self): self.model.cmx.dematerialize()

class TwoTier(Transcode):
    """cmx_two_tier: state cold (compressed bytes in host memory only), warm (compressed bytes on the GPU) or hot
    (bfloat16 on the GPU, and its compressed bytes too unless lean)"""
    def __init__(self, *args):
        super().__init__(*args); self.state, self.lean = "cold", False
    def held(self):
        return {"cold": 0, "warm": self.comp, "hot": self.bf + (0 if self.lean else self.comp)}[self.state]
    def promote(self):
        """to hot: (pcie, decode) seconds"""
        p = self.copy_in() if self.state == "cold" else 0.0
        d = self.decode(self.lean); self.state = "hot"; self.split = (p, d); return p, d
    def demote(self):
        """hot -> warm (no copy; cold if lean)"""
        self.model.cmx.dematerialize(); self.state = "cold" if self.lean else "warm"
    def drop(self):
        """warm -> cold"""
        self.model.cmx.offload(); self.state = "cold"
    def load(self): self.promote()
    def evict(self):
        if self.state == "hot": self.demote()
        if self.state == "warm": self.drop()

def stream_two_tier(tenants, room, r):
    """the request stream for cmx_two_tier (see the docstring); fills r"""
    lru, lat, toks = OrderedDict(), [], 0                  # lru: the fine-tunes on the GPU (warm or hot), oldest first
    n_hot = n_warm = n_cold = demotions = drops = 0; pcie, dec = [], []; most, most_hot = 0, 0
    used = lambda: sum(tenants[k].held() for k in lru)
    if CUDA: torch.cuda.reset_peak_memory_stats(dev)
    sync(); t_all = time.time()
    for n in stream:
        t0 = time.time(); t = tenants[n]
        if t.state == "hot": n_hot += 1; lru.move_to_end(n)
        else:
            need = t.bf + (t.comp if t.state == "cold" and not t.lean else 0)
            for k in [k for k in lru if k != n and tenants[k].state == "hot"]:     # demote the oldest hot ones first
                if used() + need <= room: break
                tenants[k].demote(); demotions += 1
                if tenants[k].state == "cold": del lru[k]
            for k in [k for k in lru if k != n and tenants[k].state == "warm"]:    # then drop the oldest warm ones
                if used() + need <= room: break
                tenants[k].drop(); drops += 1; del lru[k]
            if t.state == "cold": n_cold += 1
            else: n_warm += 1
            p, d = t.promote(); pcie.append(p); dec.append(d)
            lru[n] = True; lru.move_to_end(n)
        most = max(most, len(lru)); most_hot = max(most_hot, sum(tenants[k].state == "hot" for k in lru))
        o = t.model.generate(ids, max_new_tokens=a.new_tokens, min_new_tokens=a.new_tokens, **kw); sync()
        toks += o.shape[1] - a.prompt_len; lat.append(time.time() - t0)
    total = time.time() - t_all; lat.sort(); swaps = n_warm + n_cold
    r.update(total_s=total, tok_s=toks / total, swaps=swaps, swap_s=sum(pcie) + sum(dec), swap_pcie_s=sum(pcie), swap_decode_s=sum(dec),
             hit_rate=n_hot / len(stream), gpu_hit_rate=(n_hot + n_warm) / len(stream), hits_hot=n_hot, hits_warm=n_warm, misses_cold=n_cold,
             demotions=demotions, drops=drops, max_resident=most, max_hot=most_hot, lean=[k for k, t in tenants.items() if t.lean],
             latency_p50=statistics.median(lat), latency_p95=lat[int(0.95 * (len(lat) - 1))], latency_max=lat[-1],
             peak_bytes=(torch.cuda.max_memory_allocated(dev) - r["_m0"]) if CUDA else 0,
             resident_at_end={k: tenants[k].state for k in lru})
    for k in list(lru): tenants[k].evict()
    lru.clear()

def run_policy(pol):
    import gc; gc.collect()                                   # the last policy's models (model.cmx is a cycle) and their host memory
    if CUDA: torch.cuda.empty_cache()
    sync(); m0 = alloc()
    fixed, tenants, base_files = 0, {}, None
    if pol == "bf16":
        for name, fd, _, _ in fts: tenants[name] = BF16(name, fd)
    else:
        pool = cmx_torch.BufferPool(); refs = None
        given = pol in ("cmx_ref", "cmx_transcode", "cmx_two_tier")
        if given:
            base_files = {p: cmx_torch.upload_file(p, dev) for p in shards(a.base)}
            refs = {os.path.basename(p)[: -len(".safetensors")]: t for p, t in base_files.items()}
        cls = {"cmx_transcode": Transcode, "cmx_two_tier": TwoTier}.get(pol, CMX)
        for name, fd, rd, ad in fts: tenants[name] = cls(name, fd, rd if given else ad, refs, pool)
        sync(); fixed = alloc() - m0                            # base, parse tables, buffers: always on the GPU
    r = {"fixed_bytes": fixed, "tenant_bytes": {n: t.cost for n, t in tenants.items()}}
    if pol in ("cmx_transcode", "cmx_two_tier"): r["compressed_bytes"] = {n: t.comp for n, t in tenants.items()}
    room = budget - fixed
    costs = sorted(t.cost for t in tenants.values()); fit = 0
    while fit < len(costs) and sum(costs[:fit + 1]) <= room: fit += 1
    if pol == "cmx_two_tier":                                   # one hot (with its compressed bytes) and the most warm
        hot = min(t.bf + t.comp for t in tenants.values()); cs = sorted(t.comp for t in tenants.values()); fit = 0
        if hot <= room:
            fit = 1
            while fit < len(cs) and hot + sum(cs[:fit]) <= room: fit += 1
        elif min(t.bf for t in tenants.values()) <= room: fit = 1          # one hot, lean
    r["room_bytes"] = room; r["fit_at_most"] = fit                # fine-tunes resident at once, the smallest first
    need = {n: (t.bf if pol == "cmx_two_tier" else t.cost) for n, t in tenants.items()}   # two-tier: one hot, lean
    over = [n for n, c in need.items() if c > room]
    if over: raise SystemExit(f"{pol}: --budget-gb {a.budget_gb} leaves {room / 1e9:.1f} GB after the fixed "
                              f"{fixed / 1e9:.1f} GB, too little for {', '.join(over)} ({max(need[n] for n in over) / 1e9:.1f} GB)")
    if pol == "cmx_two_tier":
        for t in tenants.values(): t.lean = t.bf + t.comp > room
    # check each fine-tune once (and time its first load from pinned host memory)
    loads, check, check_warm, split = {}, {}, {}, {}
    for n, t in tenants.items():
        sync(); s = time.time(); t.load(); sync(); loads[n] = time.time() - s
        with torch.no_grad(): check[n] = sha(t.model(x).logits) == ref[n]
        if isinstance(t, Transcode): split[n] = t.split
        if isinstance(t, TwoTier):                              # demoted to warm and promoted again (decode only)
            t.demote(); t.promote()
            with torch.no_grad(): check_warm[n] = sha(t.model(x).logits) == ref[n]
        t.evict()
        if CUDA: torch.cuda.empty_cache()
    r["load_s"] = loads; r["logits_equal"] = check
    if split: r["load_split_s"] = split; r["logits_equal_after_demote"] = check_warm
    # warm-up (the first full-length generate in a process runs at about half speed): one tenant, twice
    t = tenants[stream[0]]; t.load()
    for _ in range(2): t.model.generate(ids, max_new_tokens=a.new_tokens, min_new_tokens=a.new_tokens, **kw)
    sync(); t.evict()
    # the stream
    if pol == "cmx_two_tier":
        r["_m0"] = m0; stream_two_tier(tenants, room, r); del r["_m0"]
        del tenants, base_files
        if CUDA: torch.cuda.empty_cache()
        return r
    lru, used, lat, swaps, swap_s = OrderedDict(), 0, [], 0, 0.0
    pcie, dec = [], []
    if CUDA: torch.cuda.reset_peak_memory_stats(dev)
    sync(); t_all = time.time(); toks = 0
    for n in stream:
        t0 = time.time(); t = tenants[n]
        if n in lru: lru.move_to_end(n)
        else:
            while lru and used + t.cost > room:
                old, _ = lru.popitem(last=False); tenants[old].evict(); used -= tenants[old].cost
            s = time.time(); t.load(); sync(); dt = time.time() - s; swap_s += dt; swaps += 1
            p, d = t.split if isinstance(t, Transcode) else (dt, 0.0); pcie.append(p); dec.append(d)
            lru[n] = True; used += t.cost
        o = t.model.generate(ids, max_new_tokens=a.new_tokens, min_new_tokens=a.new_tokens, **kw); sync()
        toks += o.shape[1] - a.prompt_len; lat.append(time.time() - t0)
    total = time.time() - t_all
    lat.sort()
    r.update(total_s=total, tok_s=toks / total, swaps=swaps, swap_s=swap_s, hit_rate=1 - swaps / len(stream),
             swap_pcie_s=sum(pcie), swap_decode_s=sum(dec),
             latency_p50=statistics.median(lat), latency_p95=lat[int(0.95 * (len(lat) - 1))], latency_max=lat[-1],
             peak_bytes=(torch.cuda.max_memory_allocated(dev) - m0) if CUDA else 0, resident_at_end=list(lru))
    for t in tenants.values():
        if getattr(t, "model", None) is not None and t.name in lru: t.evict()
    del tenants, base_files
    if CUDA: torch.cuda.empty_cache()
    return r

def release():
    """frees what a finished policy left: its models (reference cycles through their hooks), the GPU's cached blocks
    and the pinned host blocks torch caches (else the next policy's pinned bytes come on top of them)"""
    import gc; gc.collect()
    if not CUDA: return
    torch.cuda.empty_cache()
    f = getattr(getattr(torch, "accelerator", None), "empty_host_cache", None) or getattr(torch._C, "_host_emptyCache", None)
    if f is not None: f()

for pol in a.policies.split(","):
    try: res["policies"][pol] = run_policy(pol)
    except Exception as e:
        import traceback; res["policies"][pol] = {"error": traceback.format_exc()[-1500:]}
    release()
    print(pol, json.dumps({k: v for k, v in res["policies"][pol].items() if k not in ("tenant_bytes",)})[:1500], flush=True); save()
res["done"] = True; save(); print("done", flush=True)
