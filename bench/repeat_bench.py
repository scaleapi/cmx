#!/usr/bin/env python3
"""Whether a generation-throughput figure depends on what ran before it in the process: models loaded one after
another in one process (each freed before the next), each timed --reps times at each batch size.

    repeat_bench.py --run LABEL=MODE=MODEL_DIR[=ARC_DIR] [--run ...] --out RES.json      (MODE: plain | cmx)

Same generation loop for every model (greedy, its own end token, use_cache), --prompt-len random tokens, --new-tokens
new tokens, one warm-up generate of 8 tokens before the timed ones.
"""
import argparse, gc, glob, json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from transformers import AutoModelForCausalLM, GenerationConfig

ap = argparse.ArgumentParser()
ap.add_argument("--run", action="append", required=True); ap.add_argument("--batches", default="1,16")
ap.add_argument("--reps", type=int, default=3); ap.add_argument("--prompt-len", type=int, default=128)
ap.add_argument("--new-tokens", type=int, default=128); ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = torch.device("cuda", 0); res = {"gpu": torch.cuda.get_device_name(0), "runs": []}
g = torch.Generator().manual_seed(0)
for spec in a.run:
    label, mode, md, *rest = spec.split("=")
    if mode == "plain": m = AutoModelForCausalLM.from_pretrained(md, dtype=torch.bfloat16).to(dev).eval()
    else:
        import cmx_torch
        m = cmx_torch.load_model(md, sorted(glob.glob(os.path.join(rest[0], "*.cmx"))), device=dev, prefetch="compact")
    m.generation_config = GenerationConfig(eos_token_id=m.config.eos_token_id, pad_token_id=0)
    r = {"label": label, "mode": mode, "times": {}}
    for B in [int(b) for b in a.batches.split(",")]:
        ids = torch.randint(0, 32000, (B, a.prompt_len), generator=g).to(dev)
        kw = dict(attention_mask=torch.ones_like(ids), do_sample=False, pad_token_id=0, use_cache=True)
        m.generate(ids, max_new_tokens=8, min_new_tokens=8, **kw); torch.cuda.synchronize()
        ts = []
        for _ in range(a.reps):
            t = time.time(); o = m.generate(ids, max_new_tokens=a.new_tokens, min_new_tokens=a.new_tokens, **kw)
            torch.cuda.synchronize(); ts.append(B * (o.shape[1] - a.prompt_len) / (time.time() - t))
        r["times"][B] = ts
    print(json.dumps(r), flush=True); res["runs"].append(r); json.dump(res, open(a.out, "w"), indent=1)
    del m; gc.collect(); torch.cuda.empty_cache()
res["done"] = True; json.dump(res, open(a.out, "w"), indent=1)
