"""Decode-ahead for DFloat11 (the dfloat11 package), scheduled exactly as cmx's (python/cmx_torch.py,
CompressedModel.enable_prefetch), so that the two can be compared with the same policy.

DFloat11 decodes each compressed module (the embedding, each decoder layer, the output head) in a forward pre-hook,
on the current stream, into one shared buffer.  enable(model, mode) records the order the modules run in, replaces
those hooks, and decodes module i + 1 on a side stream while module i computes:
  mode "fast": consecutive modules never share a buffer (two or three buffers, each as big as its largest module);
  mode "compact": the modules bigger than 1.5x the median (embedding, output head) share buffer 0 and the layers
  alternate between it and buffer 1; a module whose buffer is the previous module's is decoded when it runs.
The kernel, its launch geometry and the weight injection are DFloat11's own (dfloat11/dfloat11.py, get_hook); only
the output buffer and the stream differ.  Single GPU, no CPU offload.  Nothing upstream is changed."""
import math
import torch
import torch.nn as nn


def _inject(m, w):
    if isinstance(m, nn.Linear): m.weight = w.view(m.out_features, m.in_features)
    elif isinstance(m, nn.Embedding): m.weight = w.view(m.num_embeddings, m.embedding_dim)
    else:
        for sub, x in zip(m.weight_injection_modules, torch.tensor_split(w, m.split_positions)):
            sub.weight = x.view(sub.out_features, sub.in_features)


class Prefetch:
    BIG_MODULE_FACTOR = 1.5     # compact: modules bigger than this times the median (embedding, head) share buffer 0
    MAX_FAST_BUFFERS = 3        # fast: neighbours in the (cyclic) order never share, so three colours always suffice

    def __init__(self, model, mode, device):
        from dfloat11 import dfloat11 as D
        import cupy as cp
        self.D, self.cp = D, cp
        cfg = getattr(model.config, "dfloat11_config", None) or {}
        self.tpb = tuple(cfg.get("threads_per_block", D.threads_per_block)); self.bpt = cfg.get("bytes_per_thread", D.bytes_per_thread)
        mods = [m for m in model.modules() if hasattr(m, "encoded_exponent")]
        if any(hasattr(m, "offloaded_tensors") for m in mods): raise ValueError("CPU offload: not supported here")
        order = []
        hs = [m.register_forward_pre_hook(lambda mod, _a: order.append(mod)) for m in mods]
        with torch.no_grad(): model(torch.zeros((1, 1), dtype=torch.long, device=device))
        for h in hs: h.remove()
        for m in mods: m._forward_pre_hooks.clear()      # DFloat11's decode hooks (the only pre-hooks it registers)
        n = len(order); self.order, self.n = order, n
        size = {id(m): m.sign_mantissa.numel() for m in order}
        pos, color = {}, {}
        for i, m in enumerate(order): pos.setdefault(id(m), []).append(i)
        if mode == "compact":
            s = sorted(size[id(m)] for m in order); typical = s[len(s) // 2]
            for m in order:
                if size[id(m)] > typical * self.BIG_MODULE_FACTOR: color[id(m)] = 0
            prev = 0
            for m in order:
                if id(m) not in color: color[id(m)] = 1 - prev
                prev = color[id(m)]
        elif mode == "fast":
            for i, m in enumerate(order):
                if id(m) in color: continue
                used = {color[id(order[(j + d) % n])] for j in pos[id(m)] for d in (-1, 1) if id(order[(j + d) % n]) in color}
                color[id(m)] = next(c for c in range(self.MAX_FAST_BUFFERS) if c not in used)
        else: raise ValueError(mode)
        need = {}
        for m in order: need[color[id(m)]] = max(need.get(color[id(m)], 0), size[id(m)])
        D.TensorManager._tensors.clear(); torch.cuda.empty_cache()      # DFloat11's own shared buffer: ours instead
        self.bufs = {c: torch.empty(k, dtype=torch.bfloat16, device=device) for c, k in need.items()}
        self.buf = {id(m): self.bufs[color[id(m)]][:size[id(m)]] for m in order}
        self.ahead = [color[id(order[i])] != color[id(order[(i + 1) % n])] for i in range(n)]
        self.side = torch.cuda.Stream(device)
        self.ev_ready = [torch.cuda.Event() for _ in order]; self.ev_free = [torch.cuda.Event() for _ in order]
        self.armed, self.pos = [False] * n, 0
        self.index = {id(m): i for i, m in enumerate(order)}
        for m in mods: m.register_forward_pre_hook(lambda mod, _a: self.step(mod))
        self.mode, self.buffer_bytes = mode, sum(b.numel() * 2 for b in self.bufs.values())

    def decode(self, m, stream):
        out = self.buf[id(m)]; n_el, n_bytes = m.sign_mantissa.numel(), m.encoded_exponent.numel()
        grid = (int(math.ceil(n_bytes / (self.tpb[0] * self.bpt))),)
        with self.cp.cuda.Device(out.device.index), self.cp.cuda.ExternalStream(stream.cuda_stream):
            self.D._decode(grid=grid, block=self.tpb, shared_mem=m.shared_mem_size, args=[
                m.luts.data_ptr(), m.encoded_exponent.data_ptr(), m.sign_mantissa.data_ptr(), m.output_positions.data_ptr(),
                m.gaps.data_ptr(), out.data_ptr(), m.luts.shape[0], n_bytes, n_el])

    def step(self, m):
        main = torch.cuda.current_stream(self.buf[id(m)].device)
        p = self.pos
        if self.order[p] is not m:               # not the recorded order: drain, then decode this one here
            main.wait_stream(self.side); self.armed = [False] * self.n
            p = self.index[id(m)]
        q = (p + 1) % self.n; nxt = self.order[q]
        self.ev_free[p].record(main)             # all queued so far: the previous user of nxt's buffer is done
        if self.armed[p]: main.wait_event(self.ev_ready[p])
        else: self.decode(m, main)
        if self.ahead[p]:
            self.side.wait_event(self.ev_free[p]); self.decode(nxt, self.side); self.ev_ready[q].record(self.side)
        self.armed[p], self.armed[q] = False, self.ahead[p]
        self.pos = q
        _inject(m, self.buf[id(m)])


def enable(model, mode, device):
    model.df11_prefetch = Prefetch(model, mode, device)
    return model.df11_prefetch
