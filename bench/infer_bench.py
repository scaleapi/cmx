#!/usr/bin/env python3
"""Inference from compressed weights on one GPU: a model as transformers loads it (plain bfloat16), from its cmx
archives (python/cmx_torch.py), or from DFloat11's (the dfloat11 package).  One mode per process, so that each one's
memory is measured alone.

    infer_bench.py --mode plain --model MODEL_DIR --out RES.json
    infer_bench.py --mode cmx   --model MODEL_DIR --arc ARC_DIR [--group-layers G] --out RES.json
    infer_bench.py --mode df11  --model MODEL_DIR --df11 DF11_DIR [--prefetch fast|compact] --out RES.json

--prefetch with df11: DFloat11 decoding the next module ahead, scheduled exactly as cmx's (bench/df11_prefetch.py).
--cold: the files the load reads are dropped from the page cache first (posix_fadvise DONTNEED), so the load reads
them from disk.  --load-only: stop after loading (repeated load timings).  --skip-check: cmx without the per-tensor
comparison with the original files and the decode timing.  cmx loads record their phases (load_phases: build, read,
check, pack, h2d, parse, decode, schedule; each with the GPU synchronized around it; "other" is the rest of load_s).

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
ap.add_argument("--group-layers", type=int, default=1); ap.add_argument("--prefetch", choices=("fast", "compact"))
ap.add_argument("--batches", default="1,4,16,64"); ap.add_argument("--prompt-len", type=int, default=128)
ap.add_argument("--new-tokens", type=int, default=128); ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--timed-reps", type=int, default=3)
ap.add_argument("--out", required=True); ap.add_argument("--label", default=None)
ap.add_argument("--device", default="cuda")                 # cpu: a smoke test with the emulator library
ap.add_argument("--gpus", type=int, default=1)              # spread the model over this many GPUs
ap.add_argument("--plain-load", choices=("to", "device_map", "bytes"), default="to")   # plain: how transformers' model is put on the GPU
ap.add_argument("--no-tokenizer", action="store_true")     # the greedy generation from token ids (a model directory without one)
ap.add_argument("--cold", action="store_true"); ap.add_argument("--load-only", action="store_true")
ap.add_argument("--skip-check", action="store_true"); ap.add_argument("--no-verify", action="store_true")
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
dev = torch.device(a.device); CUDA = dev.type == "cuda"
res = {"mode": a.mode, "label": a.label or a.mode, "gpu": torch.cuda.get_device_name(0) if CUDA else "cpu", "torch": torch.__version__}
def sync():
    if CUDA:
        for i in range(torch.cuda.device_count()): torch.cuda.synchronize(i)
def reset_peak():
    if CUDA:
        for i in range(torch.cuda.device_count()): torch.cuda.reset_peak_memory_stats(i)
def mem(peak=False):                                        # summed over the GPUs: PyTorch's allocator only (cmx's parse
                                                            # tables are allocated by libcmxgpu; kv_capacity_tokens, from
                                                            # the free memory, counts everything)
    if not CUDA: return 0
    return sum((torch.cuda.max_memory_allocated(i) if peak else torch.cuda.memory_allocated(i)) for i in range(torch.cuda.device_count()))
class Timer:
    """CUDA events on one GPU; with several (--gpus), the wall clock between synchronizations of all of them, since
    events on the current GPU miss the decodes on the others; the wall clock on the CPU"""
    def __init__(self): self.e = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) if CUDA and a.gpus == 1 else None
    def start(self):
        if self.e: self.e[0].record()
        else: sync(); self.t = time.perf_counter()
    def stop(self):
        if self.e: self.e[1].record(); torch.cuda.synchronize(); return self.e[0].elapsed_time(self.e[1]) / 1e3
        sync(); return time.perf_counter() - self.t
def save():
    json.dump(res, open(a.out, "w"), indent=1)
def sha(t): return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]
import transformers
res["transformers"] = transformers.__version__
from transformers import AutoModelForCausalLM, AutoTokenizer
orig_bytes = sum(os.path.getsize(f) for f in glob.glob(os.path.join(a.model, "*.safetensors")))
res["orig_safetensors_bytes"] = orig_bytes

def evict(paths):                                           # drop the files from the page cache (clean pages only)
    for f in paths:
        fd = os.open(f, os.O_RDONLY)
        try: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally: os.close(fd)
read_files = sorted(glob.glob(os.path.join(a.arc, "*.cmx"))) if a.mode == "cmx" else \
    sorted(glob.glob(os.path.join(a.df11, "*.safetensors"))) if a.mode == "df11" else sorted(glob.glob(os.path.join(a.model, "*.safetensors")))
res["cold"] = a.cold and hasattr(os, "posix_fadvise")   # (not on macOS)
if res["cold"]: evict(read_files)
sync(); reset_peak(); t0 = time.time()
if a.mode == "plain":
    # "to": loaded on the host, then moved (no hooks); "device_map": accelerate places it (and, with several GPUs,
    # moves the activations with its hooks); "bytes": built like cmx's models, parameters as views of the files' bytes
    res["plain_load"] = a.plain_load if a.gpus == 1 else "device_map"
    if a.plain_load == "bytes" and a.gpus == 1:
        import cmx_torch
        cmx_torch.PHASES = {}                                 # the same phases as cmx's loads, where they apply
        model = cmx_torch.load_plain(a.model, {f: cmx_torch.upload_file(f, dev) for f in sorted(glob.glob(os.path.join(a.model, "*.safetensors")))}, dev)
        res["load_phases"] = dict(cmx_torch.PHASES); cmx_torch.PHASES = None
    else:
        kw = {"dtype": torch.bfloat16}
        if a.gpus > 1 or a.plain_load == "device_map": kw["device_map"] = a.device if a.gpus == 1 else "auto"
        try: model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
        except TypeError: kw["torch_dtype"] = kw.pop("dtype"); model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
        if "device_map" not in kw: model = model.to(dev)
elif a.mode == "cmx":
    import cmx_torch
    arcs = sorted(glob.glob(os.path.join(a.arc, "*.cmx")))
    cmx_torch.PHASES = {}
    model = cmx_torch.load_model(a.model, arcs, device=dev, group_layers=a.group_layers, prefetch=a.prefetch or False,
                                 device_map=[f"cuda:{i}" for i in range(a.gpus)] if a.gpus > 1 else None, verify=not a.no_verify)
    res["load_phases"] = dict(cmx_torch.PHASES); cmx_torch.PHASES = None; res["verify"] = not a.no_verify
    res.update(archive_bytes=sum(os.path.getsize(f) for f in arcs), group_layers=a.group_layers, prefetch=a.prefetch if model.cmx.mode == "prefetch" else None, decoded_ahead=sum(getattr(model.cmx, "ahead", [])),
               shared_buffer_bytes=sum(b.numel() for b in model.cmx.bufs.values()), buffers=len(model.cmx.bufs), groups=len(model.cmx.groups))
    res["archive_pct"] = 100 * res["archive_bytes"] / orig_bytes
else:
    from dfloat11 import DFloat11Model
    model = DFloat11Model.from_pretrained(a.df11, device=a.device) if a.gpus == 1 else DFloat11Model.from_pretrained(a.df11, device_map="auto")
    if a.prefetch:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import df11_prefetch
        pf = df11_prefetch.enable(model, a.prefetch, dev); res.update(prefetch=a.prefetch, df11_buffer_bytes=pf.buffer_bytes,
                                                                   decoded_ahead=sum(pf.ahead), groups=pf.n)
    res["df11_bytes"] = sum(os.path.getsize(f) for f in glob.glob(os.path.join(a.df11, "*.safetensors")))
    res["df11_pct"] = 100 * res["df11_bytes"] / orig_bytes
model.eval(); sync()
if CUDA:
    res["gpu_alloc_after_load"] = [torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())]
    res["gpu_free_after_load"] = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
from transformers import GenerationConfig                   # the same generation loop in every mode: greedy, the
model.generation_config = GenerationConfig(eos_token_id=model.config.eos_token_id, pad_token_id=0)   # model's own end token
res["load_s"] = time.time() - t0
if "load_phases" in res: res["load_phases"]["other"] = res["load_s"] - sum(res["load_phases"].values())
res["weights_gpu_bytes"] = mem()
print(res, flush=True); save()
if a.load_only: res["done"] = True; save(); sys.exit(0)

if a.mode == "cmx" and not a.skip_check:
    # every decoded tensor against the original files, one shard at a time
    from safetensors import safe_open
    B = model.cmx.buffer; bad, n = 0, 0
    views = {}
    for g in model.cmx.groups: views[id(g)] = g.views(B(g))
    where = {}
    for f in sorted(glob.glob(os.path.join(a.model, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys(): where[k] = f
    for g in model.cmx.groups:
        g.decode(B(g))
        for k, v in views[id(g)].items():
            with safe_open(where[k], "pt", device=str(v.device)) as h: bad += not torch.equal(v, h.get_tensor(k)); n += 1
    for k, _ in model.cmx.resident:
        v = model.get_parameter(k)
        with safe_open(where[k], "pt", device=str(v.device)) as h: bad += not torch.equal(v, h.get_tensor(k)); n += 1
    res.update(tensors_checked=n, tensors_differing=bad, decode_errors=model.cmx.errors())
    # decode time: every group once (what one forward pass decodes), and each layer group alone
    gs = model.cmx.groups; sizes = [g.size for g in gs]
    for g in gs: g.decode(B(g))
    sync(); T = Timer(); passes = []
    for _ in range(a.reps):
        T.start()
        for g in gs: g.decode(B(g))
        passes.append(T.stop())
    per = []
    for g in gs:
        T.start()
        for _ in range(5): g.decode(B(g))
        per.append((g.size, T.stop() / 5))
    big = [s / t / 1e9 for s, t in per if s == max(sizes)]
    lay = sorted(per)[len(per) // 2]
    res.update(decode_pass_s_best=min(passes), decode_pass_s_median=statistics.median(passes), decoded_bytes_per_pass=sum(sizes),
               decode_pass_gbps=sum(sizes) / min(passes) / 1e9, median_group_bytes=lay[0], median_group_s=lay[1],
               median_group_gbps=lay[0] / lay[1] / 1e9, largest_group_gbps=max(big) if big else None,
               decode_errors_after=model.cmx.errors())
    model.cmx.reset()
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
del logits
if CUDA:                                                    # KV cache tokens the memory left would hold (after a forward: DFloat11 allocates its buffer then)
    c = model.config; hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    kvb = 2 * c.num_hidden_layers * getattr(c, "num_key_value_heads", c.num_attention_heads) * hd * 2
    free = sum(torch.cuda.mem_get_info(i)[0] + torch.cuda.memory_reserved(i) - torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count()))
    res.update(kv_bytes_per_token=kvb, free_bytes_after_load=free, kv_capacity_tokens=int(free // kvb))
res["weights_gpu_bytes_after_forward"] = mem()

out = model.generate(**p, max_new_tokens=48, do_sample=False, use_cache=True, pad_token_id=(tok.pad_token_id if tok else None) or eos)
res["greedy_sha"] = sha(out)
if tok: res["greedy_text"] = tok.decode(out[0][p["input_ids"].shape[1]:], skip_special_tokens=True)[:200]
save()

# throughput
res["throughput"] = []
for B in [int(b) for b in a.batches.split(",")]:
    try:
        ids = torch.randint(0, model.config.vocab_size, (B, a.prompt_len), generator=g).to(dev); am = torch.ones_like(ids)
        kw = dict(attention_mask=am, do_sample=False, pad_token_id=eos, use_cache=True)
        # warm-up: one full-length run (the first one at a batch size runs at about half speed), then the median of reps
        reset_peak(); model.generate(ids, max_new_tokens=a.new_tokens, min_new_tokens=a.new_tokens, **kw); sync(); peak = mem(True)
        peak_gpu = [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]   # read with peak, after warm-up
        ts = []
        for _ in range(a.timed_reps):
            sync(); t = time.time()
            o = model.generate(ids, max_new_tokens=a.new_tokens, min_new_tokens=a.new_tokens, **kw)
            sync(); ts.append(time.time() - t)
        t = statistics.median(ts); new = o.shape[1] - a.prompt_len
        r = {"batch": B, "new_tokens": new, "s": t, "s_all": ts, "tok_s": B * new / t, "tok_s_min": B * new / max(ts),
             "tok_s_max": B * new / min(ts), "ms_per_step": 1e3 * t / new, "peak_bytes": peak, "peak_per_gpu": peak_gpu}
    except torch.cuda.OutOfMemoryError as e:
        r = {"batch": B, "oom": True, "oom_msg": str(e)[:500],
             "peak_per_gpu": [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]}; torch.cuda.empty_cache()
    res["throughput"].append(r); print(r, flush=True); save()
res["done"] = True; save()
