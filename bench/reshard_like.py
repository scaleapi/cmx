#!/usr/bin/env python3
"""A fine-tune's tensors written in its base model's sharding: OUT/<base shard name> holds the fine-tune's tensors
of the names that base shard holds, and OUT/extra.safetensors those the base has not (if any).  Then every shard of
every fine-tune is compressed given the same base shard (cmx c OUT/SHARD ARC --ref BASE/SHARD), and the base's files,
held once in GPU memory, are the reference of them all.  The config, tokenizer and generation files are copied.
    reshard_like.py FT_DIR BASE_DIR OUT_DIR"""
import glob, json, os, shutil, sys
from safetensors import safe_open
from safetensors.torch import save_file
ft, base, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
fwhere = {}
for f in glob.glob(os.path.join(ft, "*.safetensors")):
    with safe_open(f, "pt") as h:
        for k in h.keys(): fwhere[k] = f
done, weight_map, total = set(), {}, 0
for b in sorted(glob.glob(os.path.join(base, "*.safetensors"))):
    with safe_open(b, "pt") as h: names = [k for k in h.keys() if k in fwhere]
    ts = {}
    for k in names:
        with safe_open(fwhere[k], "pt") as h: ts[k] = h.get_tensor(k)
    save_file(ts, os.path.join(out, os.path.basename(b)), metadata={"format": "pt"}); done.update(names)
    for k, t in ts.items(): weight_map[k] = os.path.basename(b); total += t.numel() * t.element_size()
    print(os.path.basename(b), len(ts), "tensors", flush=True)
rest = sorted(set(fwhere) - done)
if rest:
    ts = {}
    for k in rest:
        with safe_open(fwhere[k], "pt") as h: ts[k] = h.get_tensor(k)
    save_file(ts, os.path.join(out, "extra.safetensors"), metadata={"format": "pt"}); print("extra", len(ts), "tensors")
    for k, t in ts.items(): weight_map[k] = "extra.safetensors"; total += t.numel() * t.element_size()
for f in os.listdir(ft):
    if f.endswith((".json", ".txt", ".model", ".tiktoken")) and not f.endswith(".safetensors.index.json"):
        shutil.copy(os.path.join(ft, f), os.path.join(out, f))
json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)
