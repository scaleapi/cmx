#!/usr/bin/env python3
"""Many fine-tunes of one base served by one vLLM engine with continuous batching, under one GPU memory budget.

    vllm_hotswap_bench.py --base BASE_DIR --ft NAME=FT_DIR=REF_ARC_DIR=ALONE_ARC_DIR [--ft ...] --policy P
                          [--lora NAME=ADAPTER_DIR ...] --budget-gb 72 --rate 2 --requests 200 --out RES.json

Requests (random prompts of --prompt-len tokens, --new-tokens generated, end token ignored) arrive as a Poisson
process at --rate per second, each for a fine-tune drawn from a Zipf distribution (--zipf, --seed), the same trace
for every policy.  One engine (the architecture of the first fine-tune, prefix caching off) runs requests of the
fine-tune whose weights it holds, with continuous batching; requests for other fine-tunes wait.  When the engine
has none left to run for its fine-tune, or another fine-tune's oldest request has waited --slice-s, it stops
admitting, drains, and swaps to the fine-tune with the oldest waiting request.  A swap writes the new weights into
vLLM's own parameter storage (model.load_weights, as a weight reload does), so the captured CUDA graphs stay valid:
  bf16       the fine-tune's bfloat16 tensors in pinned host memory, copied in;
  cmx_ref    its archives given the base: each layer group's coded bytes (pinned host) copied to the GPU, decoded
             given the base's bytes (held on the GPU), written into the parameters, freed;
  cmx_alone  the same with archives coded alone (no base on the GPU);
  lora       no swaps: LoRA adapters (bench/extract_lora.py, rank-r approximations of each fine-tune's difference
             from the base, so not the same models) served by vLLM's multi-LoRA batching over the base.  A reference
             point for latency and throughput only.
The budget counts everything this process holds on the GPU: vLLM gets --budget-gb minus what the policy holds
outside it (the base's bytes, the decode parse tables, and the largest transient copy of a swap, measured), as its
gpu_memory_utilization, so KV capacity is what is left in the same budget.  Every fine-tune's greedy tokens on a
fixed prompt are recorded after its first swap (bf16 and cmx must agree).  --repeats runs the trace again.
"""
import argparse, glob, json, os, random, re, statistics, sys, time
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")       # the model in this process (apply_model closures)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--ft", action="append", default=[]); ap.add_argument("--lora", action="append", default=[])
ap.add_argument("--policy", choices=("bf16", "cmx_ref", "cmx_alone", "lora"), required=True)
ap.add_argument("--budget-gb", type=float, default=72); ap.add_argument("--rate", type=float, default=2)
ap.add_argument("--requests", type=int, default=200); ap.add_argument("--zipf", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--prompt-len", type=int, default=512); ap.add_argument("--new-tokens", type=int, default=128)
ap.add_argument("--slice-s", type=float, default=10); ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--lora-rank", type=int, default=64); ap.add_argument("--out", required=True)
a = ap.parse_args()
import torch
import cmx_torch
from safetensors.torch import load_file
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
dev = torch.device("cuda"); GB = 1e9; total = torch.cuda.get_device_properties(0).total_memory
fts = [dict(zip(("name", "dir", "ref", "alone"), s.split("="))) for s in a.ft]
shapes = {}                                  # one engine: every fine-tune must have the same tensors (not Tulu's vocabulary)
for f in fts:
    from safetensors import safe_open
    sh = {}
    for p in glob.glob(os.path.join(f["dir"], "*.safetensors")):
        with safe_open(p, "pt") as h:
            for k in h.keys(): sh[k] = tuple(h.get_slice(k).get_shape())
    shapes[f["name"]] = sh
bad = [n for n, sh in shapes.items() if sh != shapes[fts[0]["name"]]]
if bad: sys.exit(f"tensor shapes differ from {fts[0]['name']}'s: {bad} (one engine holds one set of shapes)")
names = [f["name"] for f in fts]
res = {"args": vars(a), "policy": a.policy, "gpu": torch.cuda.get_device_name(0)}
def save(): json.dump(res, open(a.out, "w"), indent=1)

# the trace: arrival times, fine-tune, prompt
rng = random.Random(a.seed); w = [1 / (i + 1) ** a.zipf for i in range(len(fts))]
t, trace = 0.0, []
g = torch.Generator().manual_seed(a.seed)
for i in range(a.requests):
    t += rng.expovariate(a.rate); k = rng.choices(range(len(fts)), w)[0]
    trace.append((t, k, torch.randint(100, 30000, (a.prompt_len,), generator=g).tolist()))
res["trace_counts"] = {names[k]: sum(1 for _, j, _ in trace if j == k) for k in range(len(fts))}
fixed = TokensPrompt(prompt_token_ids=torch.randint(100, 30000, (32,), generator=g).tolist())
greedy = SamplingParams(max_tokens=32, temperature=0, ignore_eos=True)
sp = SamplingParams(max_tokens=a.new_tokens, temperature=0, ignore_eos=True)

# what the policy holds outside vLLM, before vLLM takes its share
torch.cuda.init(); torch.cuda.synchronize(); f0 = torch.cuda.mem_get_info()[0]     # device-wide: libcmxgpu's tables too
host, groups, refs = {}, {}, {}
t0 = time.time()
if a.policy == "bf16":
    for f in fts:
        d = {}
        for p in sorted(glob.glob(os.path.join(f["dir"], "*.safetensors"))):
            for k, v in load_file(p).items(): d[k] = v.pin_memory()
        host[f["name"]] = d
elif a.policy in ("cmx_ref", "cmx_alone"):
    if a.policy == "cmx_ref":
        refs = {os.path.basename(p)[:-len(".safetensors")]: cmx_torch.upload_file(p, dev)
                for p in sorted(glob.glob(os.path.join(a.base, "*.safetensors")))}
    layer = re.compile(r"\.layers\.(\d+)\.")
    for f in fts:
        arcs = sorted(glob.glob(os.path.join(f["ref" if a.policy == "cmx_ref" else "alone"], "*.cmx")))
        archives = [cmx_torch.Archive(p, None, refs.get(os.path.basename(p)[:-4])) for p in arcs]
        keyed = {}
        for arc in archives:
            for n in arc.tensors:
                m = layer.search(n); keyed.setdefault(int(m.group(1)) if m else n, []).append((arc, n))
        gs = []
        for key in sorted(keyed, key=lambda k: (isinstance(k, str), k if isinstance(k, int) else 0, str(k))):
            gr = cmx_torch.Group(keyed[key], dev); gr.offload(); gs.append(gr)
        for arc in archives: arc.host = None
        groups[f["name"]] = gs
    torch.cuda.empty_cache()
res["prepare_s"] = time.time() - t0
torch.cuda.synchronize(); torch.cuda.empty_cache(); held = f0 - torch.cuda.mem_get_info()[0]
transient = 0
if groups:                                   # the largest group: its coded bytes and its decoded tensors at once
    transient = max(gr.packed_bytes() + gr.size + 16 for gs in groups.values() for gr in gs)
res.update(held_outside_bytes=held, transient_bytes=transient)
budget = a.budget_gb * GB
util = (budget - held - transient - 1.0 * GB) / total     # 1 GB: CUDA context and libcmxgpu's own allocations
res["gpu_memory_utilization"] = util; save()

kw = dict(model=fts[0]["dir"], dtype="bfloat16", seed=0, gpu_memory_utilization=util, enable_prefix_caching=False,
          max_model_len=a.prompt_len + a.new_tokens + 64)
if a.policy == "lora":
    from vllm.lora.request import LoRARequest
    kw.update(model=a.base, enable_lora=True, max_loras=len(a.lora), max_cpu_loras=len(a.lora), max_lora_rank=a.lora_rank)
    lreq = {}
    for i, s in enumerate(a.lora):
        n, d = s.split("="); lreq[n] = LoRARequest(n, i + 1, d)
t0 = time.time(); llm = LLM(**kw); res["engine_load_s"] = time.time() - t0
cc = llm.llm_engine.vllm_config.cache_config; res["kv_tokens"] = cc.num_gpu_blocks * cc.block_size
eng = llm.llm_engine

current, swaps = [None], []
def swap(name):
    torch.cuda.synchronize(); t = time.time()
    if a.policy == "bf16":
        d = host[name]
        llm.apply_model(lambda model: model.load_weights(iter(d.items())))
    else:
        buf = torch.empty(max(gr.size for gr in groups[name]) + 16, dtype=torch.uint8, device=dev)
        def load(model):
            for gr in groups[name]:
                gr.activate(); gr.decode(buf); model.load_weights(iter(gr.views(buf).items())); gr.offload()
        llm.apply_model(load)
        e = max(gr.errors() for gr in groups[name])
        if e: raise RuntimeError(f"{name}: decode error {e:#x}")
        del buf
    torch.cuda.synchronize(); s = time.time() - t; current[0] = name; return s

# each fine-tune once: its greedy tokens on the fixed prompt
res["greedy"] = {}
for f in fts:
    if a.policy == "lora": o = llm.generate([fixed], greedy, lora_request=lreq[f["name"]], use_tqdm=False)
    else: swap(f["name"]); o = llm.generate([fixed], greedy, use_tqdm=False)
    res["greedy"][f["name"]] = list(o[0].outputs[0].token_ids)
torch.cuda.synchronize(); res["peak_bytes_after_checks"] = torch.cuda.max_memory_allocated(); save()

def run_trace():
    t0 = time.time(); pending = {n: [] for n in names}; nxt = 0; inflight = {}; out = []; sw = []
    def admit_ok():
        if current[0] is None: return False
        oldest = min((pending[n][0][0] for n in names if n != current[0] and pending[n]), default=None)
        return oldest is None or time.time() - t0 - oldest < a.slice_s
    while len(out) < len(trace):
        now = time.time() - t0
        while nxt < len(trace) and trace[nxt][0] <= now:
            pending[names[trace[nxt][1]]].append((trace[nxt][0], nxt)); nxt += 1
        if a.policy == "lora":
            for n in names:
                for arr, i in pending[n]:
                    eng.add_request(str(i), TokensPrompt(prompt_token_ids=trace[i][2]), sp, lora_request=lreq[n]); inflight[str(i)] = [arr, None]
                pending[n] = []
        else:
            force = False
            if not eng.has_unfinished_requests() and not (current[0] and pending[current[0]] and admit_ok()):
                waiting = [(pending[n][0][0], n) for n in names if pending[n]]
                if waiting:
                    n = min(waiting)[1]
                    if n != current[0]: sw.append(swap(n))
                    # The engine is idle and n holds the oldest request: admit it even if another fine-tune has
                    # waited past the slice, or nothing is ever admitted and the loop spins forever.
                    force = True
                elif nxt < len(trace): time.sleep(max(0.0, min(0.05, trace[nxt][0] - (time.time() - t0)))); continue
            if current[0] and (force or admit_ok()):
                for arr, i in pending[current[0]]:
                    eng.add_request(str(i), TokensPrompt(prompt_token_ids=trace[i][2]), sp); inflight[str(i)] = [arr, None]
                pending[current[0]] = []
        if eng.has_unfinished_requests():
            for o in eng.step():
                r = inflight.get(o.request_id)
                if r is None: continue
                now = time.time() - t0
                if r[1] is None and o.outputs and len(o.outputs[0].token_ids) > 0: r[1] = now
                if o.finished: out.append({"lat": now - r[0], "ttft": (r[1] or now) - r[0], "tokens": len(o.outputs[0].token_ids)})
        elif nxt < len(trace) and a.policy == "lora": time.sleep(max(0.0, min(0.05, trace[nxt][0] - (time.time() - t0))))
    dur = time.time() - t0; lat = sorted(x["lat"] for x in out); ttft = sorted(x["ttft"] for x in out)
    q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))]
    return {"duration_s": dur, "tok_s": sum(x["tokens"] for x in out) / dur, "lat_p50": q(lat, .5), "lat_p90": q(lat, .9),
            "lat_p99": q(lat, .99), "ttft_p50": q(ttft, .5), "ttft_p90": q(ttft, .9), "swaps": len(sw),
            "swap_s_mean": statistics.mean(sw) if sw else 0.0, "swap_s_all": sw}

res["runs"] = []
for rep in range(a.repeats):
    r = run_trace(); res["runs"].append(r); save(); print({k: v for k, v in r.items() if k != "swap_s_all"}, flush=True)
for k in ("tok_s", "lat_p50", "lat_p90", "ttft_p50", "swap_s_mean"):
    v = [r[k] for r in res["runs"]]; res[k + "_median"] = statistics.median(v); res[k + "_range"] = [min(v), max(v)]
res["peak_bytes"] = torch.cuda.max_memory_allocated(); res["done"] = True; save()
