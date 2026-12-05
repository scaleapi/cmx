#!/usr/bin/env python3
"""For each shard of a fine-tune, a reference file holding the base model's tensors of the same names, so that each
shard can be compressed given its own reference (cmx c SHARD ARC --ref OUT/SHARD.ref), however the two models were
sharded.  bf16ref pairs tensors by name.     align_refs.py FT_DIR BASE_DIR OUT_DIR"""
import glob, os, sys
from safetensors import safe_open
from safetensors.torch import save_file
ft, base, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
where = {}
for f in glob.glob(os.path.join(base, "*.safetensors")):
    with safe_open(f, "pt") as h:
        for k in h.keys(): where[k] = f
for f in sorted(glob.glob(os.path.join(ft, "*.safetensors"))):
    with safe_open(f, "pt") as h: names = list(h.keys())
    ts = {}
    for k in names:
        if k in where:
            with safe_open(where[k], "pt") as h: ts[k] = h.get_tensor(k)
    save_file(ts, os.path.join(out, os.path.basename(f)[: -len(".safetensors")] + ".ref"))
    print(os.path.basename(f), len(ts), "of", len(names), "tensors in the base", flush=True)
