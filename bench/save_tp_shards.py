#!/usr/bin/env python3
"""Each tensor-parallel rank's weights as vLLM itself holds them (its sharded-state files, as vLLM's
examples/features/sharded_state/save_sharded_state_offline.py writes them), for compressing per rank for
python/cmx_vllm.py's tensor-parallel loading.

    save_tp_shards.py --model MODEL_DIR --tp 2 --out DIR [--max-size-gb 5]

writes DIR/model-rank-R-part-P.safetensors (vLLM's parameter names: fused qkv_proj and gate_up_proj, each rank's
slice, the vocabulary padded as vLLM pads it).  Compress each with `bf16ref c F F.cmx` (or cmx c), keeping the name
(model-rank-R-part-P.cmx)."""
import argparse, json, os, time
# the work is in main(): with tensor parallelism vLLM starts its ranks by spawning processes, which import this file
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tp", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-size-gb", type=float, default=5); ap.add_argument("--gpu-mem", type=float, default=0.95)
    a = ap.parse_args()
    from vllm import LLM
    os.makedirs(a.out, exist_ok=True); t = time.time()
    llm = LLM(model=a.model, dtype="bfloat16", tensor_parallel_size=a.tp, enforce_eager=True, max_model_len=1024,
              gpu_memory_utilization=a.gpu_mem, seed=0)
    llm.llm_engine.engine_core.save_sharded_state(path=a.out, pattern="model-rank-{rank}-part-{part}.safetensors", max_size=int(a.max_size_gb * 2**30))
    files = sorted(f for f in os.listdir(a.out) if f.endswith(".safetensors"))
    print(json.dumps({"files": len(files), "bytes": sum(os.path.getsize(os.path.join(a.out, f)) for f in files), "s": time.time() - t}))


if __name__ == "__main__":
    main()
