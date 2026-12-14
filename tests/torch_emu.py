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

for tied, shard, pf, dm in ((False, None, False, None), (True, None, False, None), (False, "200KB", False, None),
                             (False, None, True, None), (True, None, True, None), (False, "200KB", True, None),
                             (False, None, "compact", None), (True, None, "compact", None), (False, "200KB", "compact", None),
                             (False, "200KB", True, ["cpu", "cpu"])):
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
        name = f"tied={tied} shards={len(sts)} prefetch={pf}" + (f" device_map={dm}" if dm else "")
        # the first two (untied, tied) with the embedding and the output head decoded by hooks, like real-sized ones
        small = not shard and not pf and not dm
        m = cmx_torch.load_model(d, arcs, device="cpu", group_layers=2 if shard else 1, prefetch=pf, device_map=dm,
                                 keep_below=256 << 10 if small else 1 << 20)
        if small: check("model.embed_tokens" in m.cmx.hooked and "lm_head" in m.cmx.hooked and
                        not any("embed" in k or "lm_head" in k for k, _ in m.cmx.resident),
                        f"{name}: the embedding and the output head are decoded by hooks")
        if pf is True: check(m.cmx.mode == "prefetch" and all(m.cmx.ahead), f"{name}: every group is decoded ahead")
        if pf == "compact": check(m.cmx.mode == "prefetch" and sum(m.cmx.ahead) >= len(m.cmx.ahead) - 3 and len(m.cmx.bufs) == 2,
                                  f"{name}: compact: two buffers, all but the transitions around the big groups decoded ahead ({sum(m.cmx.ahead)}/{len(m.cmx.ahead)})")
        # every tensor of every group, decoded, against the file
        orig = {}
        for f in sts:
            with safe_open(os.path.join(d, f), "pt") as h:
                for k in h.keys(): orig[k] = h.get_tensor(k)
        bad = 0
        for g in m.cmx.groups:
            b = m.cmx.buffer(g); g.decode(b)
            for k, v in g.views(b).items(): bad += not torch.equal(v, orig[k])
        for k, _ in m.cmx.resident: bad += not torch.equal(m.get_parameter(k), orig[k])
        check(bad == 0 and m.cmx.errors() == 0, f"{name}: every tensor decodes bit for bit ({len(orig)} tensors)")
        m.cmx.reset()
        ref = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16).eval()     # the original model, as transformers loads it
        x = torch.randint(0, 1000, (2, 17))
        with torch.no_grad(): a, b = ref(x).logits, m(x).logits
        check(torch.equal(a, b), f"{name}: logits equal the original model's (max diff {(a.float() - b.float()).abs().max().item():.3g})")
        ga = ref.generate(x, max_new_tokens=12, do_sample=False); gb = m.generate(x, max_new_tokens=12, do_sample=False)
        check(torch.equal(ga, gb), f"{name}: greedy generation equals the original model's")
        # transcoded to plain bfloat16 (each group decoded once into a buffer of its own, no hooks), and back
        h0, nh = len(m.cmx.hooks), len(m.cmx.hooked)
        nb = m.cmx.materialize()
        for buf in m.cmx.bufs.values(): buf.zero_()          # the shared buffers are no longer read
        with torch.no_grad(): c = m(x).logits
        gc = m.generate(x, max_new_tokens=12, do_sample=False)
        check(m.cmx.materialized and nb == sum(g.size for g in m.cmx.groups) == m.cmx.materialized_bytes() and len(m.cmx.hooks) == h0 - nh
              and torch.equal(a, c) and torch.equal(ga, gc), f"{name}: materialized: logits and generation equal the original model's")
        m.cmx.dematerialize()
        with torch.no_grad(): c = m(x).logits
        try: m.cmx.check_views(); views = True
        except RuntimeError: views = False
        check(not m.cmx.materialized and m.cmx.materialized_bytes() == 0 and len(m.cmx.hooks) == h0 and views and torch.equal(a, c),
              f"{name}: dematerialized: decoding from the shared buffers again, logits equal")
        bs = sorted(b.numel() for b in m.cmx.bufs.values()); extra = sum(bs[:-1])     # decoding ahead: one or two more buffers
        check(len(m.cmx.bufs) <= 3 and m.cmx.gpu_bytes() - extra < sum(os.path.getsize(os.path.join(d, f)) for f in sts) * 1.5,
              f"{name}: memory held is bounded ({len(m.cmx.bufs)} buffers)")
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
# several fine-tunes of one base: the base's file bytes held once (the base runs from them, and they are every
# fine-tune's reference), the fine-tunes sharing one buffer pool and run in turns
for pf in (False, "fast"):
    torch.manual_seed(2)
    cfg = Qwen3Config(vocab_size=1000, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=64, max_position_embeddings=256)
    base = AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16)
    with tempfile.TemporaryDirectory() as bd, tempfile.TemporaryDirectory() as f1, tempfile.TemporaryDirectory() as f2:
        base.save_pretrained(bd); bf = os.path.join(bd, "model.safetensors")
        fts = []
        for fd in (f1, f2):
            with torch.no_grad():
                for p in base.parameters(): p.add_(torch.randn_like(p) * 1e-3 * (torch.rand_like(p) < 0.5))
            base.save_pretrained(fd); ff = os.path.join(fd, "model.safetensors")
            subprocess.run([CMX, "c", ff, ff + ".cmx", "--ref", bf], check=True, capture_output=True); fts.append((fd, ff + ".cmx"))
        rt = cmx_torch.upload_file(bf, "cpu")
        bm = cmx_torch.load_plain(bd, {bf: rt}, device="cpu")
        pool = cmx_torch.BufferPool()
        ms = [cmx_torch.load_model(fd, [arc], device="cpu", refs={arc: rt}, pool=pool, prefetch=pf) for fd, arc in fts]
        refm = [AutoModelForCausalLM.from_pretrained(fd, dtype=torch.bfloat16).eval() for fd, _ in fts]
        rb = AutoModelForCausalLM.from_pretrained(bd, dtype=torch.bfloat16).eval()
        x = torch.randint(0, 1000, (2, 11)); ok = True
        with torch.no_grad():
            for i in (0, 1, 0, 1, 1, 0):
                ok &= torch.equal(ms[i](x).logits, refm[i](x).logits)
            ok &= torch.equal(bm(x).logits, rb(x).logits)
            g = ms[1].generate(x, max_new_tokens=6, do_sample=False); ok &= torch.equal(g, refm[1].generate(x, max_new_tokens=6, do_sample=False))
        check(ok and all(m.cmx.errors() == 0 for m in ms), f"two fine-tunes sharing a base and a buffer pool (prefetch={pf}), run in turns: logits equal")
        check(len(pool.bufs) <= 3 and all(m.cmx.bufs is pool.bufs for m in ms), f"two fine-tunes (prefetch={pf}): one set of buffers")
        # a cold tier: the first fine-tune's compressed bytes moved to host memory and back
        packed = lambda m: sum(g.held_bytes() for g in m.cmx.groups)        # compressed bytes in device memory
        import gc, weakref
        live = [weakref.ref(g.packed) for g in ms[0].cmx.groups if g.packed is not None]     # the bytes packed at load
        held = packed(ms[0]); ms[0].cmx.offload(); cold = packed(ms[0])
        gc.collect()
        check(len(live) > 0 and all(w() is None for w in live), f"two fine-tunes (prefetch={pf}): offload() really frees the packed bytes (nothing else holds them)")
        with torch.no_grad():
            ok = torch.equal(ms[1](x).logits, refm[1](x).logits)
            ms[0].cmx.activate(); ok &= torch.equal(ms[0](x).logits, refm[0](x).logits)
        check(held > 0 and cold == 0, f"two fine-tunes (prefetch={pf}): offloading frees the compressed bytes ({held} -> {cold})")
        check(ok, f"two fine-tunes (prefetch={pf}): offloaded and activated again, logits equal")
        # transcoding one fine-tune to plain bfloat16 while the other keeps decoding from the shared pool
        eq = lambda i: torch.equal(ms[i](x).logits, refm[i](x).logits)
        def views_ok(m):
            try: m.cmx.check_views(); return True
            except RuntimeError: return False
        nbuf, h0, c0 = len(pool.bufs), len(ms[0].cmx.hooks), ms[0].cmx
        with torch.no_grad():
            c0.materialize()
            spans = [(b_.data_ptr(), b_.data_ptr() + b_.numel()) for b_ in pool.bufs.values()]
            ok = c0 not in pool.models and len(pool.bufs) == nbuf and len(c0.hooks) == h0 - len(c0.hooked) and \
                not any(s0 <= p.data_ptr() < s1 for p in ms[0].parameters() for s0, s1 in spans)
            check(ok, f"two fine-tunes (prefetch={pf}): one materialized: out of the pool, its hooks off, no parameter in the shared buffers")
            ok = True
            for i in (0, 1, 0, 1, 1, 0): ok &= eq(i)
            check(ok, f"two fine-tunes (prefetch={pf}): one materialized: logits equal in turns with one decoding from the pool")
            for b_ in pool.bufs.values(): b_.zero_()
            ms[1].cmx.reset()                    # its decodes started ahead were in the buffers just cleared
            ok = eq(0) and eq(1)
        check(ok, f"two fine-tunes (prefetch={pf}): the shared buffers cleared: the materialized one does not read them")
        mp = {n: p.data_ptr() for n, p in ms[0].named_parameters()}
        pool.ensure({k: b_.numel() + 4096 for k, b_ in pool.bufs.items()})          # the pool grows
        with torch.no_grad():
            ok = all(p.data_ptr() == mp[n] for n, p in ms[0].named_parameters()) and views_ok(ms[1]) and eq(1) and eq(0)
        check(ok, f"two fine-tunes (prefetch={pf}): the pool grows: the pool's model is re-pointed, the materialized one keeps its buffers")
        c0.dematerialize()
        with torch.no_grad():
            ok = c0 in pool.models and len(c0.hooks) == h0 and c0.materialized_bytes() == 0 and views_ok(ms[0]) and \
                all(b_.numel() >= g.size for g in c0.groups for b_ in [c0.buffer(g)])
            for i in (0, 1, 0, 0, 1): ok &= eq(i)
        check(ok, f"two fine-tunes (prefetch={pf}): dematerialized: back in the (grown) pool, logits equal in turns")
        # the transcode-on-miss path: offloaded, activated, materialized, the compressed copy then freed
        c0.offload()
        try: c0.materialize(); raised = False
        except RuntimeError: raised = True
        ok = raised and not c0.materialized and c0 in pool.models
        with torch.no_grad():
            c0.activate(); nb = c0.materialize(free_compressed=True)
            ok &= nb > 0 and packed(ms[0]) == 0 and c0.compressed_bytes() > 0 and c0.materialized
            for i in (0, 1, 0): ok &= eq(i)
        check(ok, f"two fine-tunes (prefetch={pf}): offload -> activate -> materialize (compressed copy freed): logits equal")
        with torch.no_grad():
            c0.dematerialize(); c0.activate(); ok = packed(ms[0]) == held and views_ok(ms[0])
            for i in (0, 1, 0): ok &= eq(i)
        check(ok, f"two fine-tunes (prefetch={pf}): back to the compressed tier and activated: logits equal")
# bench/hotswap_bench.py on the CPU (a smoke test of every policy, transcoding ones included): four fine-tunes of
# one base, a budget that forces swaps, and one so small that a hot two-tier fine-tune cannot keep its compressed copy
import json
torch.manual_seed(3)
# (the bench's tokens go up to 32000; the embedding and the head, 2 MB each, are the groups decoded, the rest is kept)
cfg = Qwen3Config(vocab_size=32000, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                  num_key_value_heads=1, head_dim=16, tie_word_embeddings=False, max_position_embeddings=256)
base = AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16)
with tempfile.TemporaryDirectory() as root:
    bd = os.path.join(root, "base"); base.save_pretrained(bd); bf = os.path.join(bd, "model.safetensors"); args = []
    for i in range(4):
        fd, rd, ad = (os.path.join(root, f"{k}{i}") for k in ("ft", "ref", "alone"))
        with torch.no_grad():
            for p in base.parameters(): p.add_(torch.randn_like(p) * 1e-3 * (torch.rand_like(p) < 0.5))
        base.save_pretrained(fd); os.makedirs(rd); os.makedirs(ad); ff = os.path.join(fd, "model.safetensors")
        subprocess.run([CMX, "c", ff, os.path.join(rd, "model.cmx"), "--ref", bf], check=True, capture_output=True)
        subprocess.run([CMX, "c", ff, os.path.join(ad, "model.cmx")], check=True, capture_output=True)
        args += ["--ft", f"ft{i}={fd}={rd}={ad}"]
    bench = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench", "hotswap_bench.py")
    # cmx_ref and cmx_alone left out: they decode on every forward, which the emulator does at about 0.1 MB/s (and
    # the sections above test that path); the transcoding policies decode once per load
    pols = ("bf16", "cmx_transcode", "cmx_two_tier")
    for gb in (0.0105, 0.005):
        out = os.path.join(root, f"hs{gb}.json")
        pr = subprocess.run([sys.executable, bench, "--device", "cpu", "--base", bd, *args, "--budget-gb", str(gb), "--requests", "12",
                             "--prompt-len", "4", "--new-tokens", "2", "--policies", ",".join(pols),
                             "--out", out], capture_output=True, text=True)
        res = json.load(open(out)) if os.path.exists(out) else {}; got = res.get("policies", {})
        for pol in pols:
            r = got.get(pol, {"error": pr.stderr[-800:]})
            ok = "error" not in r and len(r["logits_equal"]) == 4 and all(r["logits_equal"].values()) and r["swaps"] > 0 and \
                abs(r["swap_pcie_s"] + r["swap_decode_s"] - r["swap_s"]) < 1e-3 + 0.2 * r["swap_s"]
            if pol == "cmx_two_tier":
                ok = ok and all(r["logits_equal_after_demote"].values()) and r["hits_hot"] + r["hits_warm"] + r["misses_cold"] == 12
                ok = ok and (bool(r["lean"]) if gb < 0.006 else not r["lean"])
            if pol in ("cmx_transcode", "cmx_two_tier"):         # something is transcoded: the two 2 MB groups
                ok = ok and r["swap_decode_s"] > 0 and r["fit_at_most"] >= 1 and min(r["tenant_bytes"].values()) >= 4 * 10**6
            info = {k: r[k] for k in ("swaps", "fit_at_most", "hits_hot", "hits_warm", "misses_cold", "lean") if k in r}
            check(ok, f"hotswap_bench --device cpu --budget-gb {gb} {pol}: runs, logits equal {info}{r.get('error', '')[-600:]}")
# the dial: some layers kept decoded, the rest compressed (load_model compressed_layers=, or gpu_budget= picking it)
torch.manual_seed(3)
cfg = Qwen3Config(vocab_size=1000, hidden_size=256, intermediate_size=512, num_hidden_layers=6, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=64, max_position_embeddings=256)
ref = AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).eval()
with tempfile.TemporaryDirectory() as d:
    ref.save_pretrained(d); st = os.path.join(d, "model.safetensors")
    subprocess.run([CMX, "c", st, st + ".cmx"], check=True, capture_output=True)
    ref = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16).eval()
    with safe_open(st, "pt") as h: orig = {k: h.get_tensor(k) for k in h.keys()}
    x = torch.randint(0, 1000, (2, 17))
    with torch.no_grad(): a = ref(x).logits
    ga = ref.generate(x, max_new_tokens=8, do_sample=False)
    for pf in (False, "compact", "fast"):
        size = {}
        for c in (0, 1, 3, 6):
            m = cmx_torch.load_model(d, [st + ".cmx"], device="cpu", prefetch=pf, compressed_layers=c)
            name = f"dial: {c} of 6 layers compressed, prefetch={pf}"
            bad = sum(not torch.equal(m.get_parameter(k), orig[k]) for k, _ in m.cmx.resident)
            check(len(m.cmx.layer_groups) == c and len(m.cmx.decoded_layers) == 6 - c and m.cmx.compressed_layers == c and
                  bad == 0 and m.cmx.errors() == 0, f"{name}: {6 - c} layers kept decoded, bit for bit")
            with torch.no_grad(): b = m(x).logits; b2 = m(x).logits
            check(torch.equal(a, b) and torch.equal(a, b2), f"{name}: logits equal the original model's, twice")
            check(torch.equal(ga, m.generate(x, max_new_tokens=8, do_sample=False)), f"{name}: greedy generation equals the original's")
            if pf and c >= 2: check(m.cmx.mode == "prefetch" and sum(m.cmx.ahead) > 0, f"{name}: decoding ahead ({sum(m.cmx.ahead)}/{len(m.cmx.ahead)})")
            size[c] = m.cmx.gpu_bytes()
        # more layers compressed, fewer bytes; except that decoding ahead starts at 2 compressed layers, with a second
        # (fast, an odd number of groups: a third) layer-sized buffer, which in a model this small outweighs the layers
        check(size[0] > size[1] > size[6] and size[3] > size[6],
              f"dial (prefetch={pf}): GPU bytes fall as more layers are compressed {size}")
        for target in (size[3], (size[1] + size[3]) // 2, size[0] + 1):
            m = cmx_torch.load_model(d, [st + ".cmx"], device="cpu", prefetch=pf, gpu_budget=target)
            c = m.cmx.compressed_layers; got = m.cmx.gpu_bytes()
            fewer = cmx_torch.load_model(d, [st + ".cmx"], device="cpu", prefetch=pf, compressed_layers=c - 1).cmx.gpu_bytes() if c else None
            with torch.no_grad(): b = m(x).logits
            check(got == m.cmx.estimated_bytes and got <= target and (fewer is None or fewer > target) and torch.equal(a, b),
                  f"dial (prefetch={pf}): gpu_budget {target} picks {c} compressed layers, {got} bytes (exact estimate), one fewer "
                  f"would not fit ({fewer}), logits equal")
        try: cmx_torch.load_model(d, [st + ".cmx"], device="cpu", prefetch=pf, gpu_budget=size[6] // 2); ok = False
        except ValueError: ok = True
        check(ok, f"dial (prefetch={pf}): a budget below the all-compressed size is refused")
    # offloaded and activated again: the layers kept decoded stay, the logits still equal
    m = cmx_torch.load_model(d, [st + ".cmx"], device="cpu", prefetch="compact", compressed_layers=3)
    m.cmx.offload(); cold = m.cmx.gpu_bytes(buffers=False); m.cmx.activate()
    with torch.no_grad(): b = m(x).logits
    check(cold == sum(t.numel() for _, t in m.cmx.resident) and torch.equal(a, b), "dial: offloaded, only the decoded layers stay; activated, logits equal")
# integrity (as cmx d checks it): corrupt archives and a wrong reference are refused at load; a damaged header does
# not hang; a layer whose shards were compressed with different sub-stream sizes; a dropped model leaves its pool
import gc, weakref
torch.manual_seed(5)
cfg = Qwen3Config(vocab_size=1000, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=2,
                  num_key_value_heads=1, head_dim=64, max_position_embeddings=256)
mk = lambda: AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).eval()
with tempfile.TemporaryDirectory() as root:
    d, b2, b3 = (os.path.join(root, k) for k in ("ft", "base", "other"))
    base = mk(); base.save_pretrained(b2); mk().save_pretrained(b3)
    with torch.no_grad():
        for p_ in base.parameters(): p_.add_(torch.randn_like(p_) * 1e-3 * (torch.rand_like(p_) < 0.5))
    base.save_pretrained(d); st = os.path.join(d, "model.safetensors"); bst = os.path.join(b2, "model.safetensors")
    ref = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16).eval()
    x = torch.randint(0, 1000, (2, 11))
    with torch.no_grad(): a = ref(x).logits
    arc, rarc = st + ".cmx", st + ".ref.cmx"
    subprocess.run([CMX, "c", st, arc], check=True, capture_output=True)
    subprocess.run([CMX, "c", st, rarc, "--ref", bst], check=True, capture_output=True)
    A = cmx_torch.Archive(arc, verify=False); data = bytearray(open(arc, "rb").read())
    def refused(path, **kw):
        try: cmx_torch.load_model(d, [path], device="cpu", keep_below=1 << 16, **kw); return False
        except (ValueError, RuntimeError): return True
    # a bit flipped in the middle of a coded block, and in the last byte of a raw segment
    seg = max((s_ for s_ in A.segs if s_[0] != cmx_torch.K_RAW), key=lambda s_: s_[5])
    bad = bytearray(data); bad[seg[4] + seg[5] // 2] ^= 0x10; open(arc + ".c", "wb").write(bad)
    check(refused(arc + ".c"), "integrity: a bit flipped inside a coded block is refused at load")
    raws = [s_ for s_ in A.segs if s_[0] == cmx_torch.K_RAW and s_[1] > 0]
    if raws:
        bad = bytearray(data); bad[raws[-1][4] + raws[-1][5] - 1] ^= 0x01; open(arc + ".r", "wb").write(bad)
        check(refused(arc + ".r"), "integrity: a bit flipped in a raw segment is refused at load")
    # given the reference: the right one loads, logits equal; another file of the same size is refused
    good = cmx_torch.load_model(d, [rarc], device="cpu", keep_below=1 << 16, refs={rarc: cmx_torch.upload_file(bst, "cpu")})
    with torch.no_grad(): ok = torch.equal(a, good(x).logits)
    check(ok, "integrity: given the right reference, verified at load, logits equal")
    check(refused(rarc, refs={rarc: cmx_torch.upload_file(os.path.join(b3, "model.safetensors"), "cpu")}),
          "integrity: a wrong reference (same size) is refused at load")
    del good
    # a read past the end of the file (a damaged safetensors header length) raises instead of looping
    try: A.raw(A.olen - 4, 64); ok = False
    except ValueError: ok = True
    check(ok, "integrity: Archive.raw past the end of the file raises")
    # one group over shards made with different sub-stream sizes (-s 32 and the default): separate plans
    sd = os.path.join(root, "sh"); ref.save_pretrained(sd, max_shard_size="150KB")
    sts = sorted(f for f in os.listdir(sd) if f.endswith(".safetensors")); arcs = []
    for i, f in enumerate(sts):
        subprocess.run([CMX, "c", os.path.join(sd, f), os.path.join(sd, f + ".cmx")] + (["-s", "32"] if i % 2 else []),
                       check=True, capture_output=True)
        arcs.append(os.path.join(sd, f + ".cmx"))
    sws = {cmx_torch.Archive(p_, verify=False).sw for p_ in arcs}
    m = cmx_torch.load_model(sd, arcs, device="cpu", group_layers=2, keep_below=1 << 16)
    with torch.no_grad(): ok = torch.equal(a, m(x).logits)
    check(len(sts) > 1 and len(sws) == 2 and ok, f"shards with sub-streams of {sorted(sws)} weights in one group: logits equal ({len(sts)} shards)")
    del m
    # a model dropped by its user is freed: the pool holds it weakly
    pool = cmx_torch.BufferPool()
    m = cmx_torch.load_model(d, [arc], device="cpu", keep_below=1 << 16, pool=pool, verify=False)
    w = weakref.ref(m.cmx); n1 = len(pool.models); del m; gc.collect()
    check(n1 == 1 and w() is None and len(pool.models) == 0 and pool.owner is None, "a model dropped by its user leaves its pool and is freed")
# the layer split over GPUs, at Llama-3.3-70B's sizes: 40 and 40 layers on two (41 and 39 overflowed the first GPU),
# and the embedding's and the output head's devices get fewer layers than the middle ones on four
h, L = 8192, 2 * (8192 * 8192 * 2 + 2 * 8192 * 1024 + 3 * 8192 * 28672 + 2 * 8192); E = 128256 * h * 2
two, four = cmx_torch.split_layers([L] * 80, E, E + 2 * h, [0, 1]), cmx_torch.split_layers([L] * 80, E, E + 2 * h, [0, 1, 2, 3])
c4 = [four.count(d) for d in range(4)]
check([two.count(0), two.count(1)] == [40, 40] and sorted(two) == two and sum(c4) == 80 and c4[0] < c4[1] and c4[3] < c4[2],
      f"layer split, Llama-3.3-70B sizes: {two.count(0)}/{two.count(1)} on two devices, {c4} on four")
print("torch_emu:", "all passed" if not fails else f"{fails} failed"); sys.exit(1 if fails else 0)
