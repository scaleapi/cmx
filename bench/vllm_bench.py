#!/usr/bin/env python3
"""A model in vLLM, plain or from its cmx archives (python/cmx_vllm.py), in one process: the KV cache vLLM allocates,
the greedy tokens of fixed prompts (to compare between modes), and generation throughput at several batch sizes.

    vllm_bench.py --model MODEL_DIR [--arc ARC_DIR --prefetch compact [--compressed-layers C]] [--eager | --graphs MODE] --label L --out RES.json

--graphs: "default" (vLLM's own: torch.compile and piecewise/full CUDA graphs; plain only), or "full" (no
torch.compile, the whole forward captured in a CUDA graph, decode kernels included).  --eager: neither.
--compressed-layers C: only C decoder layers compressed, the others decoded once at load (the dial; default all).
--tp N: tensor parallel (cmx: the archives of vLLM's per-rank shards, bench/save_tp_shards.py, and the plugin entry
point installed, since the ranks run in other processes); --quant fp8, --cpu-offload-gb G: vLLM's own.
"""
import argparse, hashlib, json, os, sys, time
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")       # the model in this process: the loader registered here
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
# the work is in main(): with tensor parallelism vLLM starts its ranks by spawning processes, which import this file
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--arc"); ap.add_argument("--prefetch")
    ap.add_argument("--compressed-layers", type=int)
    ap.add_argument("--eager", action="store_true"); ap.add_argument("--graphs", choices=("default", "full"))
    ap.add_argument("--batches", default="1,16,64"); ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--new-tokens", type=int, default=128); ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.9); ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=1); ap.add_argument("--quant"); ap.add_argument("--cpu-offload-gb", type=float)
    a = ap.parse_args()
    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    res = {"label": a.label, "mode": "cmx" if a.arc else "plain", "eager": a.eager, "graphs": a.graphs, "prefetch": a.prefetch,
           "compressed_layers": a.compressed_layers}
    def save(): json.dump(res, open(a.out, "w"), indent=1)
    kw = dict(model=a.model, dtype="bfloat16", seed=0, gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len, tensor_parallel_size=a.tp)
    if a.quant: kw["quantization"] = a.quant
    if a.cpu_offload_gb: kw["cpu_offload_gb"] = a.cpu_offload_gb
    res.update(tp=a.tp, quant=a.quant, cpu_offload_gb=a.cpu_offload_gb)
    if a.arc:
        import cmx_vllm
        kw.update(load_format="cmx", model_loader_extra_config={"archives": a.arc, "prefetch": a.prefetch, "cyclic": a.eager or a.graphs is None,
                                                                             "compressed_layers": a.compressed_layers})
    if a.eager: kw["enforce_eager"] = True
    elif a.graphs == "full": kw["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL"}
    torch.cuda.synchronize(); t0 = time.time()
    llm = LLM(**kw)
    res["load_s"] = time.time() - t0
    import vllm; res["vllm"] = vllm.__version__
    try:
        cc = llm.llm_engine.vllm_config.cache_config
        res.update(kv_blocks=cc.num_gpu_blocks, block_size=cc.block_size, kv_tokens=cc.num_gpu_blocks * cc.block_size)
    except Exception as e: res["kv_error"] = repr(e)[:200]
    res["gpu_allocated_after_load"] = torch.cuda.memory_allocated()
    save(); print(res, flush=True)
    g = torch.Generator().manual_seed(0)
    fixed = [TokensPrompt(prompt_token_ids=torch.randint(0, 32000, (24,), generator=g).tolist()) for _ in range(4)]
    out = llm.generate(fixed, SamplingParams(max_tokens=48, temperature=0, ignore_eos=True), use_tqdm=False)
    toks = [o.outputs[0].token_ids for o in out]
    res["greedy_tokens"] = [list(t) for t in toks]; res["greedy_sha"] = hashlib.sha256(json.dumps(res["greedy_tokens"]).encode()).hexdigest()[:16]
    save()
    res["throughput"] = []
    for B in [int(b) for b in a.batches.split(",")]:
        ps = [TokensPrompt(prompt_token_ids=torch.randint(0, 32000, (a.prompt_len,), generator=g).tolist()) for _ in range(B)]
        sp = SamplingParams(max_tokens=a.new_tokens, temperature=0, ignore_eos=True)
        llm.generate(ps, sp, use_tqdm=False); torch.cuda.synchronize()          # full-length warm-up
        ts = []
        for _ in range(3):
            t = time.time(); o = llm.generate(ps, sp, use_tqdm=False); torch.cuda.synchronize(); ts.append(time.time() - t)
        t = sorted(ts)[1]; n = sum(len(x.outputs[0].token_ids) for x in o)
        r = {"batch": B, "new_tokens": n, "s": t, "s_all": ts, "tok_s": n / t, "ms_per_step": 1e3 * t / a.new_tokens}
        res["throughput"].append(r); print(r, flush=True); save()
    res["done"] = True; save()


if __name__ == "__main__":
    main()
