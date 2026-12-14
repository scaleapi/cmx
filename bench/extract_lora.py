#!/usr/bin/env python3
"""A LoRA adapter (PEFT format) approximating a fine-tune's difference from its base: for each attention and MLP
projection, the best rank-r approximation of W_ft - W_base (randomized SVD on the GPU), as B @ A with lora_alpha = r.
The embedding, output head and norms are left out, so the adapter is a lossy stand-in for the fine-tune: a reference
point for serving cost (vLLM multi-LoRA), not the same model.  Records each matrix's relative error.
    extract_lora.py BASE_DIR FT_DIR OUT_DIR [--rank 64]"""
import argparse, glob, json, os
import torch
from safetensors import safe_open
from safetensors.torch import save_file
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("ft"); ap.add_argument("out"); ap.add_argument("--rank", type=int, default=64)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
def index(d):
    w = {}
    for f in glob.glob(os.path.join(d, "*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys(): w[k] = f
    return w
bw, fw = index(a.base), index(a.ft)
out, err = {}, []
torch.manual_seed(0)
for k in sorted(fw):
    if not k.endswith(".weight") or k.split(".")[-2] not in TARGETS or k not in bw: continue
    with safe_open(fw[k], "pt", device="cuda") as h: wf = h.get_tensor(k).float()
    with safe_open(bw[k], "pt", device="cuda") as h: wb = h.get_tensor(k).float()
    d = wf - wb
    U, S, V = torch.svd_lowrank(d, q=a.rank, niter=4)
    r = S.sqrt()
    B, A = (U * r).to(torch.bfloat16), (r[:, None] * V.T).to(torch.bfloat16)
    err.append(((d - B.float() @ A.float()).norm() / d.norm().clamp_min(1e-30)).item())
    p = "base_model.model." + k[: -len(".weight")]
    out[p + ".lora_A.weight"] = A.contiguous().cpu(); out[p + ".lora_B.weight"] = B.contiguous().cpu()
save_file(out, os.path.join(a.out, "adapter_model.safetensors"))
json.dump({"peft_type": "LORA", "r": a.rank, "lora_alpha": a.rank, "target_modules": list(TARGETS), "lora_dropout": 0.0,
           "bias": "none", "task_type": "CAUSAL_LM", "fan_in_fan_out": False, "base_model_name_or_path": a.base},
          open(os.path.join(a.out, "adapter_config.json"), "w"), indent=1)
s = sorted(err)
print(json.dumps({"matrices": len(err), "rel_err_median": s[len(s) // 2], "rel_err_max": s[-1],
                  "bytes": os.path.getsize(os.path.join(a.out, "adapter_model.safetensors"))}))
