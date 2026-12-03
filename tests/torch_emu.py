#!/usr/bin/env python3
"""python/cmx_torch.py on the CPU emulator (make cmx libcmxgpu_emu.so): tiny random Qwen3 models (tied and untied
embeddings, one and several shards), compressed with cmx, run from their archives.  Every weight must decode bit for
bit, and the logits and greedy generations must equal those of the original model.  Needs torch and transformers.
    tests/torch_emu.py ./cmx"""
import os, subprocess, sys, tempfile
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import cmx_torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, Qwen3Config

CMX = sys.argv[1] if len(sys.argv) > 1 else "./cmx"
fails = 0
def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what, flush=True); fails += not ok

for tied, shard in ((False, None), (True, None), (False, "200KB")):
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=1000, hidden_size=256, intermediate_size=512, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=64, tie_word_embeddings=tied, max_position_embeddings=256)
    ref = AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).eval()
    with tempfile.TemporaryDirectory() as d:
        ref.save_pretrained(d, **({"max_shard_size": shard} if shard else {}))
        sts = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
        arcs = []
        for f in sts:
            subprocess.run([CMX, "c", os.path.join(d, f), os.path.join(d, f + ".cmx")], check=True, capture_output=True)
            arcs.append(os.path.join(d, f + ".cmx"))
        name = f"tied={tied} shards={len(sts)}"
        m = cmx_torch.load_model(d, arcs, device="cpu", group_layers=2 if shard else 1)
        # every tensor of every group, decoded, against the file
        orig = {}
        for f in sts:
            with safe_open(os.path.join(d, f), "pt") as h:
                for k in h.keys(): orig[k] = h.get_tensor(k)
        bad = 0
        for g in m.cmx.groups:
            g.decode(m.cmx.buf)
            for k, v in g.views(m.cmx.buf).items(): bad += not torch.equal(v, orig[k])
        for g, t in m.cmx.resident:
            for k, v in g.views(t).items(): bad += not torch.equal(v, orig[k])
        check(bad == 0 and m.cmx.errors() == 0, f"{name}: every tensor decodes bit for bit ({len(orig)} tensors)")
        ref = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16).eval()     # the original model, as transformers loads it
        x = torch.randint(0, 1000, (2, 17))
        with torch.no_grad(): a, b = ref(x).logits, m(x).logits
        check(torch.equal(a, b), f"{name}: logits equal the original model's (max diff {(a.float() - b.float()).abs().max().item():.3g})")
        ga = ref.generate(x, max_new_tokens=12, do_sample=False); gb = m.generate(x, max_new_tokens=12, do_sample=False)
        check(torch.equal(ga, gb), f"{name}: greedy generation equals the original model's")
        check(m.cmx.gpu_bytes() < sum(os.path.getsize(os.path.join(d, f)) for f in sts) * 1.5, f"{name}: memory held is bounded")
# a fine-tune given its base: the base file's bytes in (GPU) memory, the fine-tune decoded given them
torch.manual_seed(1)
cfg = Qwen3Config(vocab_size=1000, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=64, max_position_embeddings=256)
base = AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16)
with tempfile.TemporaryDirectory() as bd, tempfile.TemporaryDirectory() as fd:
    base.save_pretrained(bd)
    with torch.no_grad():
        for p in base.parameters(): p.add_(torch.randn_like(p) * 1e-3 * (torch.rand_like(p) < 0.6))
    base.save_pretrained(fd)
    bf, ff = os.path.join(bd, "model.safetensors"), os.path.join(fd, "model.safetensors")
    subprocess.run([CMX, "c", ff, ff + ".cmx", "--ref", bf], check=True, capture_output=True)
    rb = open(bf, "rb").read(); rt = torch.zeros(len(rb) + 16, dtype=torch.uint8); rt[:len(rb)] = torch.frombuffer(bytearray(rb), dtype=torch.uint8)
    m = cmx_torch.load_model(fd, [ff + ".cmx"], device="cpu", refs={ff + ".cmx": rt})
    ft = AutoModelForCausalLM.from_pretrained(fd, dtype=torch.bfloat16).eval()
    x = torch.randint(0, 1000, (2, 17))
    with torch.no_grad(): a, b = ft(x).logits, m(x).logits
    check(torch.equal(a, b) and m.cmx.errors() == 0, "fine-tune given its base: logits equal the fine-tune's")
    kinds = {s[0] for a_ in m.cmx.archives for s in a_.segs}
    check(cmx_torch.K_REF in kinds, "fine-tune given its base: the archive's segments are coded given the base")
print("torch_emu:", "all passed" if not fails else f"{fails} failed"); sys.exit(1 if fails else 0)
