"""Running a model from its cmx-compressed weights on the GPU.

The archives (cmx c SHARD.safetensors SHARD.cmx, BFR8 with 32 lanes: the default layout) are loaded into GPU memory
once and stay there, compressed.  Each transformer layer's weights are decoded, bit for bit, into one buffer that all
layers share, just before the layer runs: a forward pre-hook on the layer launches the decode kernel on the current
CUDA stream.  The layer's parameters are fixed views into that buffer, so a hook only launches the kernel.  The
embedding and the output head are decoded the same way before they run; small tensors (norms) are decoded once and
stay decoded.  Like DFloat11 (github.com/LeanModels/DFloat11, whose per-block hooks and shared buffer this follows), it
trades decode time for memory: it pays off when the model, or a longer context or bigger batch, would not fit otherwise.

    model = cmx_torch.load_model(MODEL_DIR, ["model-00001-of-00008.cmx", ...])    # config from MODEL_DIR
    model.generate(...)

A fine-tune compressed given its base (cmx c FT.safetensors FT.cmx --ref BASE.safetensors) decodes given the base's
bytes in GPU memory: Archive(path, ref=<uint8 CUDA tensor of BASE.safetensors>).

The library (libcmxgpu.so, make CUDA=1 libcmxgpu.so) is found through CMX_GPU_LIB, or next to this file or one
directory up.  With the emulator build (make libcmxgpu_emu.so) everything runs on the CPU, for tests on small models.
"""
import bisect, contextlib, ctypes, json, os, re, struct, time, weakref
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn as nn

HDR, REC = 48, 48                       # BFR8 header and segment record sizes (bf16ref.c HDR7, SEGREC7)
K_RAW, K_ALONE, K_REF = 255, 1, 2
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64, "I64": torch.int64,
          "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool}
ALIGN = 256
PHASES = None      # set to {} to time load_model's phases into it (seconds, summed; the GPU synchronized around each)


@contextlib.contextmanager
def _phase(name):
    if PHASES is None: yield; return
    if torch.cuda.is_available(): torch.cuda.synchronize()
    t = time.perf_counter()
    try: yield
    finally:
        if torch.cuda.is_available(): torch.cuda.synchronize()
        PHASES[name] = PHASES.get(name, 0.0) + time.perf_counter() - t
PAGE = 4096                      # host page size, for registering pinned memory

_lib = None
_MSG = ctypes.create_string_buffer(256)
def lib():
    global _lib
    if _lib is None:
        here = os.path.dirname(os.path.abspath(__file__))
        names = [os.environ["CMX_GPU_LIB"]] if os.environ.get("CMX_GPU_LIB") else \
            [os.path.join(d, n) for d in (here, os.path.dirname(here)) for n in ("libcmxgpu.so", "libcmxgpu_emu.so")]
        path = next((n for n in names if os.path.exists(n)), None)
        if path is None: raise FileNotFoundError("libcmxgpu.so not found (make CUDA=1 libcmxgpu.so, or set CMX_GPU_LIB)")
        L = ctypes.CDLL(path); P, S, U64P = ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64)
        L.cmxg_prepare.argtypes = [P, S, P, S, ctypes.c_uint64, S, ctypes.POINTER(ctypes.c_int), U64P, U64P, U64P, U64P, U64P,
                                   ctypes.POINTER(P), ctypes.c_char_p, S]
        L.cmxg_decode.argtypes = [P, P, P, ctypes.c_char_p, S]
        L.cmxg_decode_from.argtypes = [P, P, P, P, ctypes.c_char_p, S]
        L.cmxg_errors.argtypes = [P]; L.cmxg_errors.restype = ctypes.c_uint
        L.cmxg_free.argtypes = [P]
        L.cmxg_seg_checks.argtypes = [P, S, U64P, U64P, U64P]
        L.cmxg_ref_fingerprint.argtypes = [P, S, ctypes.c_uint64, U64P]
        _lib = L
    return _lib


def seg_checks(data, ranges):
    """the checks cmx stores for segments (bf16ref.c seg_check) of ranges [(offset, length)] of data (bytes, a
    bytearray or a CPU uint8 tensor)"""
    n = len(ranges)
    if not n: return []
    if isinstance(data, torch.Tensor): ptr, keep = data.data_ptr(), data
    elif isinstance(data, bytes): keep = ctypes.c_char_p(data); ptr = ctypes.cast(keep, ctypes.c_void_p).value     # no copy
    else: keep = (ctypes.c_char * len(data)).from_buffer(data); ptr = ctypes.addressof(keep)
    A = lambda j: (ctypes.c_uint64 * n)(*[r[j] for r in ranges]); out = (ctypes.c_uint64 * n)()
    lib().cmxg_seg_checks(ptr, n, A(0), A(1), out)
    return list(out)


def read_file(path, threads=16, chunk=64 << 20):
    """the bytes of the file at path, as a CPU uint8 tensor, read in chunks on several threads straight into it (one
    copy from the page cache; a single read() into a bytes object takes several times longer for a 10 GB file)"""
    n = os.path.getsize(path); t = torch.empty(n, dtype=torch.uint8)
    if not n: return t
    mv, fd = memoryview(t.numpy()), os.open(path, os.O_RDONLY)
    def rd(o):
        m, got = mv[o:o + chunk], 0
        while got < len(m):
            k = os.preadv(fd, [m[got:]], o + got)
            if k <= 0: raise IOError(f"{path}: short read")
            got += k
    try:
        with ThreadPoolExecutor(max(1, min(threads, os.cpu_count() or 1))) as ex: list(ex.map(rd, range(0, n, chunk)))
    finally: os.close(fd)
    return t


def ref_fingerprint(ref, rlen):
    """bf16ref.c ref_fingerprint of the reference's first rlen bytes (ref: a uint8 tensor, on any device), from the
    bytes it samples (about 3 MiB copied to the host)"""
    E, S, NS = 1 << 20, 4096, 256
    head = min(rlen, E); tl = min(rlen - head, E) if rlen > head else 0
    parts = [ref[:head]] + ([ref[rlen - tl:rlen]] if tl else []) + \
            ([ref[(rlen - S) // (NS - 1) * k:(rlen - S) // (NS - 1) * k + S] for k in range(NS)] if rlen > S else [])
    g = torch.cat([t.reshape(-1) for t in parts]).cpu().contiguous(); fp = ctypes.c_uint64()
    if lib().cmxg_ref_fingerprint(g.data_ptr(), g.numel(), rlen, ctypes.byref(fp)): raise RuntimeError("ref_fingerprint: bad sample")
    return fp.value


class Archive:
    """One cmx archive of a safetensors file: its segments and tensors, its bytes in host memory, and with a device,
    all of its bytes (and 16 more) in that device's memory (dev).  load_model does not upload whole archives: each
    Group packs the coded blocks it needs on its own device.  ref: the bytes of the reference the archive was made
    given (and 16 more), in the memory of the device it is decoded on.

    verify (default): as cmx d does, refuses a reference other than the one the archive was made given (its stored
    fingerprint) and checks the raw segments against the checks stored in their records; the coded segments' checks
    (check_at: {segment's offset in the original file: check}) are verified after their first decode (Group.verify,
    which load_model runs on every group before the model is returned)."""
    def __init__(self, path, device=None, ref=None, verify=True):
        with _phase("read"): host = read_file(path)
        data = memoryview(host.numpy())
        if len(data) < HDR or data[:4] != b"BFR8": raise ValueError(f"{path}: not a BFR8 archive (cmx c writes BFR8 by default)")
        self.sw, lanes = struct.unpack_from("<IB", data, 40)
        if lanes != 32: raise ValueError(f"{path}: {lanes} lanes; the GPU decodes archives with 32 lanes (cmx c -l 32, the default)")
        self.olen, self.rlen, self.fp = struct.unpack_from("<3Q", data, 8); ns, = struct.unpack_from("<I", data, 32)
        hasref = data[7] != 0
        if hasref and ref is None: raise ValueError(f"{path} was made given a reference (--ref): pass ref, the reference's bytes on the GPU")
        if ref is not None and ref.numel() < self.rlen + 16: raise ValueError("ref must hold the reference's bytes and 16 more")
        self.ref = ref if hasref else None
        if HDR + ns * REC > len(data): raise ValueError(f"{path}: corrupt archive (length)")
        body, pos, self.segs, self.check_at = HDR + ns * REC, 0, [], {}
        for k in range(ns):
            kind = data[HDR + k * REC]; off, ln, roff, outlen, ck = struct.unpack_from("<5Q", data, HDR + k * REC + 8)
            if off != pos or (kind not in (K_RAW, K_ALONE, K_REF)) or (kind == K_RAW and outlen != ln):
                raise ValueError(f"{path}: corrupt archive (segment {k})")
            self.segs.append((kind, off, ln, roff, body, outlen)); self.check_at[off] = ck; body += outlen; pos += ln
        if body != len(data) or pos != self.olen: raise ValueError(f"{path}: corrupt archive (length)")
        self.starts = [s[1] for s in self.segs]
        self.host, self.path = host, path      # the archive's bytes, a CPU uint8 tensor
        if verify:
            with _phase("check"): self._verify(host, path)
        hlen, = struct.unpack("<Q", self.raw(0, 8)); hdr = json.loads(self.raw(8, hlen))
        hdr.pop("__metadata__", None)
        self.tensors = {k: (v["dtype"], v["shape"], 8 + hlen + v["data_offsets"][0], 8 + hlen + v["data_offsets"][1]) for k, v in hdr.items()}
        self.dev = None
        if device is not None:
            self.dev = torch.empty(len(data) + 16, dtype=torch.uint8, device=device)
            self.dev[:len(data)].copy_(host); self.dev[len(data):].zero_()

    def _verify(self, data, path):
        if self.ref is not None and ref_fingerprint(self.ref, self.rlen) != self.fp:
            raise ValueError(f"{path}: wrong reference (its fingerprint differs from the one the archive was made given)")
        raws = [(s[4], s[2], self.check_at[s[1]]) for s in self.segs if s[0] == K_RAW]
        if raws and any(c != e for c, (_, _, e) in zip(seg_checks(data, [(a, n) for a, n, _ in raws]), raws)):
            raise ValueError(f"{path}: checksum mismatch in a raw segment: corrupt archive")

    def raw(self, off, n):
        """bytes [off, off + n) of the original file, which must lie in raw segments (the safetensors header does)"""
        out, end, mv = b"", off + n, memoryview(self.host.numpy())
        if off < 0 or n < 0 or end > self.olen: raise ValueError(f"{self.path}: corrupt archive (a range outside the file)")
        while off < end:
            i = bisect.bisect_right(self.starts, off) - 1; kind, so, ln, _, ain, _ = self.segs[i]
            if kind != K_RAW: raise ValueError("not in a raw segment")
            m = min(end, so + ln) - off
            if m <= 0: raise ValueError(f"{self.path}: corrupt archive (raw segments)")
            out += mv[ain + off - so: ain + off - so + m]; off += m
        return out

    def segments(self, start, end):
        """the segments of bytes [start, end) of the original file (a tensor's segments start and end with it)"""
        i = bisect.bisect_right(self.starts, start) - 1; out = []
        while i < len(self.segs) and self.segs[i][1] < end:
            s = self.segs[i]
            if s[1] < start or s[1] + s[2] > end:
                # a raw segment can span several tensors (adjacent raw ranges are merged): take the part inside
                if s[0] != K_RAW: raise ValueError("a coded segment crosses a tensor boundary")
                a, b = max(start, s[1]), min(end, s[1] + s[2]); s = (K_RAW, a, b - a, 0, s[4] + a - s[1], b - a)
            out.append(s); i += 1
        return out


def _dev(d):
    """a torch.device with its index ("cuda" and "cuda:0" are the same GPU but compare unequal)"""
    d = torch.device(d)
    return torch.device("cuda", torch.cuda.current_device()) if d.type == "cuda" and d.index is None else d


def pinned_empty(n):
    """n bytes of page-locked host memory (a uint8 tensor), taking n bytes rounded to a page.  torch's pinned
    allocator (pin_memory=True) rounds every allocation up to a power of two, which takes up to twice the host memory
    (a 5 GB shard: 8 GiB; a 290 MB layer: 512 MiB); this registers an ordinary allocation with cudaHostRegister
    instead, unregistered when the returned tensor is freed.  Without CUDA (the emulator): ordinary memory."""
    if not torch.cuda.is_available(): return torch.empty(n, dtype=torch.uint8)
    size = (n + PAGE - 1) // PAGE * PAGE
    big = torch.empty(size + PAGE, dtype=torch.uint8); off = (-big.data_ptr()) % PAGE
    t = big[off:off + n]; rt = torch.cuda.cudart(); ptr = t.data_ptr()
    if int(rt.cudaHostRegister(ptr, size, 0)) != 0: return torch.empty(n, dtype=torch.uint8, pin_memory=True)
    weakref.finalize(t, rt.cudaHostUnregister, ptr)
    return t


def _on(dev):
    """dev as the current CUDA device: the library allocates, launches and synchronizes on the current device"""
    if dev is not None and dev.type == "cuda" and dev.index is not None and dev.index != torch.cuda.current_device():
        return torch.cuda.device(dev)
    return contextlib.nullcontext()


class Group:
    """Tensors (archive, name) decoded together into one buffer, each at an offset aligned to ALIGN bytes.  With a
    device, the coded blocks (and raw bytes) the group needs are packed into that device's memory (packed); without
    one, the group reads the archives' uploaded bytes (Archive(..., device))."""
    def __init__(self, items, device=None):
        self.layout, segs, raws, off, self.checks = {}, [], [], 0, []
        for arc, name in items:
            dt, shape, a, b = arc.tensors[name]; self.layout[name] = (off, b - a, DTYPES[dt], shape)
            for kind, so, ln, roff, ain, alen in arc.segments(a, b):
                d = off + so - a
                if kind == K_RAW: raws.append((arc, d, ain, ln))
                else: segs.append((arc, kind, ln, d, roff, ain, alen)); self.checks.append((d, ln, arc.check_at[so], arc.path))
            off += (b - a + ALIGN - 1) // ALIGN * ALIGN
        self.size, self.plans, self.packed = off, [], None
        if device is not None:
            spans, at = [], 0                    # (archive, offset in it, length, offset in packed), runs merged
            def take(arc, ain, n):
                nonlocal at
                o = at; at += n; at += -at % 16
                if spans and spans[-1][0] is arc and spans[-1][1] + spans[-1][2] == ain and spans[-1][3] + spans[-1][2] == o:
                    spans[-1][2] += n
                else: spans.append([arc, ain, n, o])
                return o
            segs = [(arc, kind, ln, d, roff, take(arc, ain, alen), alen) for arc, kind, ln, d, roff, ain, alen in segs]
            raws = [(arc, d, take(arc, ain, ln), ln) for arc, d, ain, ln in raws]
            self.device = _dev(device)
            with _phase("h2d"):                  # the ranges the group needs, copied from the archive's host bytes
                self.packed = torch.zeros(at + 16, dtype=torch.uint8, device=self.device)
                for arc, ain, n, o in spans: self.packed[o:o + n].copy_(arc.host[ain:ain + n])
        else:
            self.device = next((arc.dev.device for arc, *_ in segs + raws), None)
        self.copies = [(None if self.packed is not None else arc.dev, d, ain, ln) for arc, d, ain, ln in raws]   # None: packed
        self.host = None                         # the packed bytes in pinned host memory while offloaded
        by = {}                                  # one plan per source (packed or archive), reference and sub-stream size
        for arc, kind, ln, d, roff, ain, alen in segs:
            src = self.packed if self.packed is not None else arc.dev
            by.setdefault((id(src), id(arc.ref), arc.sw), (src, arc, []))[2].append((kind, ln, d, roff, ain, alen))
        for src, arc, ss in by.values():
            n = len(ss); A = lambda j: (ctypes.c_uint64 * n)(*[x[j] for x in ss])
            g, msg = ctypes.c_void_p(), ctypes.create_string_buffer(256)
            ref = arc.ref
            if ref is not None and self.device is not None and _dev(ref.device) != self.device:
                raise ValueError(f"{arc.path}: the reference is on {ref.device}, the group on {self.device}")
            with _on(self.device), _phase("parse"):
                bad = lib().cmxg_prepare(src.data_ptr(), src.numel() - 16, ref.data_ptr() if ref is not None else None, arc.rlen if ref is not None else 0,
                                         arc.sw, n, (ctypes.c_int * n)(*[x[0] for x in ss]), A(1), A(2), A(3), A(4), A(5), ctypes.byref(g), msg, 256)
            if bad: raise RuntimeError(f"{arc.path}: {msg.value.decode()}")
            # src (an uploaded archive) and ref kept: the plan reads their memory.  Packed bytes are not kept here: every
            # decode passes their current address (decode_from), and offload() must be able to free them
            self.plans.append((arc.path, g, None if src is self.packed else src, ref))

    def decode(self, buf, stream=None):
        """decodes into buf (uint8, at least size bytes, on the group's device) on stream (a torch.cuda.Stream; default
        the current one), without waiting"""
        if buf.is_cuda:
            st = stream if stream is not None else torch.cuda.current_stream(buf.device); sp = st.cuda_stream
        else: st, sp = None, None
        if self.packed is None and self.host is not None: raise RuntimeError("the group is offloaded: activate() it first")
        dec, dst = (_lib or lib()).cmxg_decode_from, buf.data_ptr()
        arc = self.packed.data_ptr() if self.packed is not None else None
        with _on(buf.device):
            for path, g, _, _ in self.plans:
                if dec(g, arc, dst, sp, _MSG, 256): raise RuntimeError(f"{path}: {_MSG.value.decode()}")
        if self.copies:
            with (torch.cuda.stream(st) if st is not None else contextlib.nullcontext()):
                for src, d, ain, ln in self.copies:
                    src = self.packed if src is None else src; buf[d:d + ln].copy_(src[ain:ain + ln])

    def offload(self):
        """moves the packed bytes to pinned host memory, freeing their GPU memory (the parse tables stay)"""
        if self.packed is None: return
        if self.host is None:                    # the first time: a pinned copy, kept for later evictions
            h = pinned_empty(self.packed.numel()) if self.packed.is_cuda else torch.empty(self.packed.numel(), dtype=torch.uint8)
            h.copy_(self.packed); self.host = h
        # the plans keep their source alive: drop that reference too, or the GPU memory is never freed (decodes pass
        # the address of the bytes activate() brings back: cmxg_decode_from)
        self.plans = [(p, g, None if s is self.packed else s, r) for p, g, s, r in self.plans]
        self.packed = None

    def activate(self, stream=None):
        """copies the packed bytes back into GPU memory (asynchronously on stream, default the current one)"""
        if self.packed is not None or self.host is None: return
        with (torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()):
            self.packed = torch.empty(self.host.numel(), dtype=torch.uint8, device=self.device).copy_(self.host, non_blocking=True)

    def verify(self, buf):
        """checks buf, which holds this group's decoded tensors, against the checks the archive stores for its coded
        segments (copying buf to the host); raises ValueError naming the archive on a mismatch"""
        self.check_host(self.to_host(buf))

    def to_host(self, buf):
        """waits for the decode into buf and raises on a decode error; buf's decoded bytes copied to (pinned) host
        memory, for check_host (None: nothing to check)"""
        if not self.checks: return None
        e = self.errors()
        if e: raise ValueError(f"{self.checks[0][3]}: decode error {e:#x}: corrupt archive or wrong reference")
        h = torch.empty(self.size, dtype=torch.uint8, pin_memory=buf.is_cuda)
        return h.copy_(buf[:self.size])

    def check_host(self, h):
        """the checks of the decoded bytes h (to_host) against the stored ones (no GPU; another thread can run it)"""
        if h is None: return
        got = seg_checks(h, [(d, n) for d, n, _, _ in self.checks])
        bad = next((c for c, g in zip(self.checks, got) if c[2] != g), None)
        if bad is not None: raise ValueError(f"{bad[3]}: checksum mismatch after decoding: corrupt archive or wrong reference")

    def errors(self):
        """waits for the GPU; the error bits of the decodes so far (0: all good)"""
        e = 0
        with _on(self.device):
            for _, g, _, _ in self.plans: e |= lib().cmxg_errors(g)
        return e

    def held_bytes(self):
        return self.packed.numel() if self.packed is not None else 0

    def packed_bytes(self):
        return self.packed.numel() if self.packed is not None else (self.host.numel() if self.host is not None else 0)

    def release(self):
        """frees the plans and the packed bytes (for a group decoded once and kept)"""
        with _on(self.device):
            for _, g, _, _ in self.plans:
                if _lib is not None: _lib.cmxg_free(g)
        self.plans, self.packed, self.copies, self.host = [], None, [], None

    def views(self, buf):
        return {k: buf[o:o + n].view(dt).view(shape) for k, (o, n, dt, shape) in self.layout.items()}

    def __del__(self):
        for _, g, _, _ in getattr(self, "plans", []):
            if _lib is not None: _lib.cmxg_free(g)


@contextlib.contextmanager
def params_on_meta():
    """parameters created inside are put on the meta device (no memory, no initialization); buffers are not"""
    reg = nn.Module.register_parameter
    def on_meta(self, name, param):
        if param is not None and param.device.type != "meta": param = nn.Parameter(param.to("meta"), requires_grad=False)
        reg(self, name, param)
    nn.Module.register_parameter = on_meta
    try: yield
    finally: nn.Module.register_parameter = reg


def _to(x, d):
    if isinstance(x, torch.Tensor): return x.to(d)
    if isinstance(x, (tuple, list)): return type(x)(_to(y, d) for y in x)
    if isinstance(x, dict): return {k: _to(v, d) for k, v in x.items()}      # keyword arguments come as a dict
    return x


class CompressedModel:
    """What load_model attached to the model (model.cmx): the archives, the decode groups (g.device: where each one
    runs), the buffers they are decoded into, the tensors kept decoded, and the pre-hooks.

    Without decoding ahead, the groups of a device are decoded into one buffer of that device when their module is
    about to run.  With decoding ahead (enable_prefetch), the order in which the hooks run is recorded once, each group
    is given one of two (or three) buffers of its device so that consecutive groups do not share one, and each hook
    waits for its own group's decode and starts the next group's on a second CUDA stream of that group's device, so
    that it runs while the current layer computes."""
    def __init__(self, model, archives, groups, resident, hooked, pool=None):
        self.model, self.archives, self.groups, self.resident, self.hooked = model, archives, groups, resident, hooked
        self.mode, self.order, self.hooks, self.armed = "sync", None, [], []
        self.pool = pool if pool is not None else BufferPool()
        self.pool.models.append(self)
        for g in groups: g.buf = 0
        self._alloc()
        for o in hooked:
            self.hooks.append(model.get_submodule(o).register_forward_pre_hook(lambda mod, args, o=o: self._pre(o)))

    def _alloc(self):
        sizes = {}
        for g in self.groups: sizes[(g.device, g.buf)] = max(sizes.get((g.device, g.buf), ALIGN), g.size)
        self.pool.ensure(sizes)

    @property
    def bufs(self): return self.pool.bufs

    def buffer(self, g): return self.pool.bufs[(g.device, g.buf)]

    @property
    def buf(self):                               # the buffer of a single-device model without decoding ahead
        return next(iter(self.bufs.values()))

    def _attach(self, g):
        """points the model's parameters at the group's tensors in its buffer.  An item is (name in the archive,
        parameter names), or (tuple of names, parameter names, shape) for a parameter that is several archive tensors
        laid out one after another (vLLM's fused qkv_proj, gate_up_proj)"""
        buf = self.buffer(g); views = g.views(buf)
        for item in g.items:
            src, ns = item[0], item[1]
            if isinstance(src, tuple):
                o0 = g.layout[src[0]][0]; end = o0
                for x in src:
                    o, n_, dt, _ = g.layout[x]
                    if o != end: raise ValueError(f"{x} does not follow {src[0]} in the buffer: cannot be one view")
                    end = o + n_
                t = buf[o0:end].view(g.layout[src[0]][2]).view(item[2])
            else: t = views[src]
            prm = nn.Parameter(t, requires_grad=False)
            for n in ns:
                mod, attr = n.rsplit(".", 1) if "." in n else ("", n)
                setattr(self.model.get_submodule(mod), attr, prm)

    def _pre(self, owner):
        self.pool.take(self)
        gs = self.hooked[owner]
        if self.mode == "prefetch":
            for g in gs: self._step(g)
            return
        if self.mode == "trace": self.order.extend(gs)
        for g in gs: g.decode(self.buffer(g))

    def enable_prefetch(self, mode="fast", order=None):
        """Decode each group while the previous one computes (needs one forward pass to record the order).
        mode "fast": every group is decoded ahead; consecutive groups never share a buffer, which takes two or three
        buffers per device, each as big as its largest group (two embedding-sized ones for an untied model).
        mode "compact": the groups bigger than a layer (embedding, output head) share the first buffer and the layers
        alternate between it and one layer-sized buffer; a group whose buffer is the previous group's is decoded when
        its module runs instead of ahead (around the embedding and the output head), for less memory."""
        dev0 = self.groups[0].device
        if order is not None: self.order = list(order)        # the order the hooks run in, when it is known
        else:
            self.mode, self.order = "trace", []
            with torch.no_grad(): self.model(torch.zeros((1, 1), dtype=torch.long, device=dev0))
        order, n = self.order, len(self.order)
        if n < 2 or len({id(g) for g in order}) < 2: self.mode = "sync"; return False
        color, pos = {}, {}
        for i, g in enumerate(order): pos.setdefault(id(g), []).append(i)
        if mode == "compact":
            sizes = sorted(g.size for g in order); typical = sizes[len(sizes) // 2]
            for g in order:
                if g.size > typical * 1.5: color[id(g)] = 0
            prev = 0
            for g in order:
                if id(g) not in color: color[id(g)] = 1 - prev
                prev = color[id(g)]
        else:
            # cyclically (the next forward starts after this one ends), consecutive groups never share a buffer
            for i, g in enumerate(order):
                if id(g) in color: continue
                used = {color[id(order[(j + d) % n])] for j in pos[id(g)] for d in (-1, 1) if id(order[(j + d) % n]) in color}
                color[id(g)] = next(c for c in range(3) if c not in used)
        for g in self.groups: g.buf = color.get(id(g), 0)
        self._alloc()
        for g in self.groups: self._attach(g)
        self.pool.owner = None
        # decode position i + 1 during i unless it shares position i's buffer (same device and buffer)
        self.ahead = [(order[i].device, order[i].buf) != (order[(i + 1) % n].device, order[(i + 1) % n].buf) for i in range(n)]
        self.prefetch_mode = mode
        devs = {g.device for g in self.groups}
        self.cuda = all(d.type == "cuda" for d in devs)
        if self.cuda:
            self.side = {d: torch.cuda.Stream(d) for d in devs}
            self.ev_ready = [torch.cuda.Event() for _ in order]; self.ev_free = [torch.cuda.Event() for _ in order]
        self.armed, self.pos, self.mode = [False] * n, 0, "prefetch"
        return True

    def reset(self):
        """Forget decodes started ahead (call after decoding groups by hand into the buffers)."""
        if getattr(self, "cuda", False):
            for d in self.side: torch.cuda.synchronize(d)
        if self.mode == "prefetch": self.armed, self.pos = [False] * len(self.order), 0

    def _drain(self):
        if self.mode != "prefetch": return
        if self.cuda:
            for d, st in self.side.items(): torch.cuda.current_stream(d).wait_stream(st)
        self.armed = [False] * len(self.order)

    def _step(self, g):
        order, n = self.order, len(self.order)
        p = self.pos
        if order[p] is not g:                    # not the recorded order: find this group, or decode it here
            k = next((i for i in range(n) if order[(self.pos + i) % n] is g), None)
            self._drain()                        # decodes started ahead may be in flight, for positions skipped
            if k is None: g.decode(self.buffer(g)); return
            p = (self.pos + k) % n
        q = (p + 1) % n; nxt = order[q]; ahead = self.ahead[p]
        if self.cuda:
            main_g, main_n = torch.cuda.current_stream(g.device), torch.cuda.current_stream(nxt.device)
            self.ev_free[p].record(main_n)       # everything queued so far there: the previous user of nxt's buffer is done
            if self.armed[p]: main_g.wait_event(self.ev_ready[p])
            else: g.decode(self.buffer(g))
            if ahead:
                side = self.side[nxt.device]
                side.wait_event(self.ev_free[p]); nxt.decode(self.buffer(nxt), side); self.ev_ready[q].record(side)
        else:                                    # CPU (emulator): the same buffer schedule, decoded at once
            if not self.armed[p]: g.decode(self.buffer(g))
            if ahead: nxt.decode(self.buffer(nxt))
        self.armed[p], self.armed[q] = False, ahead
        self.pos = q

    def errors(self):
        e = 0
        for g in self.groups: e |= g.errors()
        return e | self.resident_errors

    def offload(self):
        """moves this model's compressed weights to pinned host memory (a cold tier): its GPU memory is then only the
        parse tables and the tensors kept decoded; activate() brings it back"""
        self._drain()
        if self.pool.owner is self: self.pool.owner = None
        for g in self.groups: g.offload()
        self.resident_state = False

    def activate(self, wait=True):
        """copies this model's compressed weights back to GPU memory (one host-to-GPU copy of the compressed bytes)"""
        for g in self.groups: g.activate()
        if wait and any(g.device.type == "cuda" for g in self.groups):
            for d in {g.device for g in self.groups}: torch.cuda.synchronize(d)
        self.resident_state = True

    def check_views(self):
        """raises if a parameter that should view a buffer (or a kept-decoded tensor) was replaced by a copy"""
        spans = [(b.data_ptr(), b.data_ptr() + b.numel()) for b in self.bufs.values()] + \
                [(t.data_ptr(), t.data_ptr() + t.numel()) for _, t in self.resident]
        bad = [n for n, p in self.model.named_parameters() if not any(a <= p.data_ptr() < b for a, b in spans)]
        if bad: raise RuntimeError(f"parameters no longer view the decode buffers: {bad[:3]}")

    def compressed_bytes(self):
        return sum(g.packed_bytes() for g in self.groups)

    def gpu_bytes(self, buffers=True):
        """memory held for the weights: the packed coded blocks, the tensors kept decoded, the bfloat16 copy when
        materialized, and the (shared) buffers"""
        return sum(g.held_bytes() for g in self.groups) + sum(t.numel() for _, t in self.resident) + \
            self.materialized_bytes() + (sum(b.numel() for b in self.bufs.values()) if buffers else 0)

    # Transcoding to plain bfloat16: a fine-tune stored compressed, decoded once when it gets hot, then run without
    # decoding at all.  materialize() and dematerialize() leave the compressed bytes where they are (on the GPU, or
    # offloaded to host memory) unless asked to move them; offload() and activate() work in every state.

    @property
    def materialized(self):
        return getattr(self, "_mat", None) is not None

    def materialize(self, free_compressed=False):
        """Transcodes the weights to plain bfloat16 in GPU memory: decodes every group once into a buffer of its own
        (one decode launch per group, on the current stream), points the parameters at those buffers and takes the
        decode pre-hooks off, so that the model then runs as a plain bfloat16 model.  The model leaves its buffer
        pool meanwhile: the pool's other models keep using (and may grow) the shared buffers without touching this
        one.  The compressed bytes must be in GPU memory (activate() first if offloaded).  Waits for the decodes and
        raises if any failed.  free_compressed: then moves the compressed bytes out of GPU memory (as offload(): a
        pinned host copy is made the first time and kept), so that only the bfloat16 copy is left there.  Returns
        the bytes decoded (0 if already materialized)."""
        if self.materialized:
            if free_compressed:
                for g in self.groups: g.offload()
            return 0
        self._drain()
        if self.pool.owner is self: self.pool.owner = None
        mat = {}
        for g in self.groups:                    # raises (nothing changed yet) if a group is offloaded
            b = torch.empty(g.size, dtype=torch.uint8, device=g.device); g.decode(b); mat[id(g)] = b
        for d in {g.device for g in self.groups}:
            if d.type == "cuda": torch.cuda.synchronize(d)
        e = 0
        for g in self.groups: e |= g.errors()
        if e: raise RuntimeError(f"materialize: decode errors {e:#x}")
        for g in self.groups: self._attach_to(g, mat[id(g)])
        n = len(self.hooked)                     # the first n hooks are the decode pre-hooks (one per hooked module)
        for h in self.hooks[:n]: h.remove()
        self.hooks = self.hooks[n:]
        if self in self.pool.models: self.pool.models.remove(self)
        self._mat = mat
        if free_compressed:
            for g in self.groups: g.offload()
        return sum(b.numel() for b in mat.values())

    def dematerialize(self):
        """Undoes materialize(): the parameters view the shared decode buffers again, the decode pre-hooks are put
        back and the bfloat16 copy is freed (dropping to the compressed tier costs no copy when the compressed bytes
        are still in GPU memory; otherwise activate() before running the model again)."""
        if not self.materialized: return
        if self not in self.pool.models: self.pool.models.append(self)
        self._alloc()                            # the pool may have been replaced or grown meanwhile
        for g in self.groups: self._attach(g)
        self.hooks = [self.model.get_submodule(o).register_forward_pre_hook(lambda mod, args, o=o: self._pre(o))
                      for o in self.hooked] + self.hooks
        if self.mode == "prefetch": self.armed, self.pos = [False] * len(self.order), 0
        self._mat = None

    def materialized_bytes(self):
        """GPU memory held by the bfloat16 copy (0 unless materialized)"""
        return sum(b.numel() for b in self._mat.values()) if self.materialized else 0

    def _attach_to(self, g, buf):
        """as _attach, the parameters of group g viewing buf instead of the group's shared buffer"""
        views = g.views(buf)
        for item in g.items:
            src, ns = item[0], item[1]
            if isinstance(src, tuple):
                o0 = g.layout[src[0]][0]; end = o0
                for x in src:
                    o, n_, _, _ = g.layout[x]
                    if o != end: raise ValueError(f"{x} does not follow {src[0]} in the buffer: cannot be one view")
                    end = o + n_
                t = buf[o0:end].view(g.layout[src[0]][2]).view(item[2])
            else: t = views[src]
            prm = nn.Parameter(t, requires_grad=False)
            for n in ns:
                mod, attr = n.rsplit(".", 1) if "." in n else ("", n)
                setattr(self.model.get_submodule(mod), attr, prm)

    def keep_decoded(self, groups):
        """decodes each of these groups once and keeps its tensors decoded (resident bfloat16, one allocation per
        tensor, like ordinary weights): their parameters point at the decoded copies, the groups and their compressed
        bytes are freed, and their modules' pre-hooks decode nothing more.  Call before enable_prefetch (which then
        orders only the groups left).  Tensors kept decoded stay in GPU memory through offload()."""
        drop = {id(g) for g in groups}
        if not drop: return
        self._drain(); self.pool.take(self)
        for g in groups:
            g.decode(self.buffer(g)); self._attach(g)          # the parameters view the buffer (fused ones too) ...
            for item in g.items:                               # ... and are copied out of it
                ns = item[1]; t = self.model.get_parameter(ns[0]).data.clone(); prm = nn.Parameter(t, requires_grad=False)
                for n in ns:
                    mod, attr = n.rsplit(".", 1) if "." in n else ("", n)
                    setattr(self.model.get_submodule(mod), attr, prm)
                self.resident.append((item[0] if isinstance(item[0], str) else ns[0], t.view(-1).view(torch.uint8)))
            self.resident_errors |= g.errors(); g.release()
        self.groups = [g for g in self.groups if id(g) not in drop]
        self.hooked = {o: [g for g in gs if id(g) not in drop] for o, gs in self.hooked.items()}
        self.layer_groups = [g for g in getattr(self, "layer_groups", []) if id(g) not in drop]


def _spread(n, c):
    """c of n positions, evenly spaced (all of them for c = n): the layer groups the dial keeps compressed"""
    return sorted({int((j + 0.5) * n / c) for j in range(c)}) if c else []


def _buffer_need(cm, groups, prefetch, order):
    """{(device, number): bytes} of the buffers these groups need with this prefetch setting and hook order, worked
    out by enable_prefetch itself on a stand-in model that records the sizes instead of allocating them"""
    if not prefetch or order is None or not groups:
        need = {}
        for g in groups: need[(g.device, 0)] = max(need.get((g.device, 0), ALIGN), g.size)
        return need
    ids = {id(g) for g in groups}; saved = [(g, g.buf) for g in cm.groups]
    rec = type("SizeRecorder", (), {})(); rec.sizes, rec.owner = {}, None
    rec.ensure = lambda sizes: setattr(rec, "sizes", dict(sizes))
    s = object.__new__(CompressedModel); s.groups, s.pool, s.mode = groups, rec, "sync"; s._attach = lambda g: None
    try: s.enable_prefetch("fast" if prefetch is True else prefetch, order=[g for g in order if id(g) in ids])
    finally:
        for g, b in saved: g.buf = b
    return rec.sizes


def _dial(cm, model, compressed_layers, gpu_budget, prefetch):
    """keeps all but compressed_layers of the layer groups decoded, or picks that count from gpu_budget (see
    load_model); returns the hook order for enable_prefetch when it is already known (None: it traces it)"""
    lg = cm.layer_groups; n = len(lg); lid = {id(g) for g in lg}
    if compressed_layers is not None and gpu_budget is not None: raise ValueError("give compressed_layers or gpu_budget, not both")
    order = None
    if gpu_budget is not None:
        if prefetch:                             # the hook order: the buffers for decoding ahead depend on it
            cm.mode, cm.order = "trace", []
            with torch.no_grad(): model(torch.zeros((1, 1), dtype=torch.long, device=cm.groups[0].device))
            cm.mode, order = "sync", cm.order
        cur = {k: b.numel() for k, b in cm.pool.bufs.items()}            # the pool's buffers never shrink
        other = [g for g in cm.groups if id(g) not in lid]
        fixed = sum(g.held_bytes() for g in other) + sum(t.numel() for _, t in cm.resident)
        dec = [sum(x[1] for x in g.layout.values()) for g in lg]          # a layer group's bfloat16 bytes, kept decoded
        est = []
        for c in range(n + 1):
            on = set(_spread(n, c)); need = _buffer_need(cm, other + [lg[i] for i in sorted(on)], prefetch, order)
            est.append(fixed + sum(lg[i].held_bytes() if i in on else dec[i] for i in range(n)) +
                       sum(max(cur.get(k, 0), need.get(k, 0)) for k in set(cur) | set(need)))
        compressed_layers = next((c for c in range(n + 1) if est[c] <= gpu_budget), None)
        if compressed_layers is None:
            raise ValueError(f"gpu_budget {gpu_budget} is below the weights' GPU bytes with every layer compressed ({est[n]})")
        cm.estimated_bytes = est[compressed_layers]
    if not 0 <= compressed_layers <= n: raise ValueError(f"compressed_layers must be between 0 and {n}")
    on = set(_spread(n, compressed_layers))
    keep = [lg[i] for i in range(n) if i not in on]; kid = {id(g) for g in keep}
    cm.compressed_layers, cm.decoded_layers = compressed_layers, [g.layer for g in keep]
    cm.keep_decoded(keep)
    return [g for g in order if id(g) not in kid] if order is not None else None


class _WeakModels:
    """the models of a pool, held weakly (a model dropped by its user is freed, and leaves the pool)"""
    def __init__(self): self.refs = []
    def _live(self):
        self.refs = [r for r in self.refs if r() is not None]
        return [r() for r in self.refs]
    def __iter__(self): return iter(self._live())
    def __len__(self): return len(self._live())
    def __contains__(self, m): return any(x is m for x in self._live())
    def append(self, m): self.refs.append(weakref.ref(m))
    def remove(self, m): self.refs = [r for r in self.refs if r() is not None and r() is not m]


class BufferPool:
    """The buffers groups are decoded into, keyed by (device, buffer number), shared by every model loaded with the
    same pool (load_model(..., pool=)), which then run one at a time.  A buffer that has to grow is reallocated and
    every model's parameters are re-pointed at it.  The model that runs next takes the pool over: decodes the
    previous one started ahead are waited for and forgotten.  The pool holds its models weakly: dropping every
    reference to a model frees it (its compressed bytes, decoded tensors and parse tables)."""
    def __init__(self):
        self.bufs, self.models, self._owner = {}, _WeakModels(), None

    @property
    def owner(self):
        return self._owner() if self._owner is not None else None

    @owner.setter
    def owner(self, m):
        self._owner = weakref.ref(m) if m is not None else None

    def ensure(self, sizes):
        grow = {k: n for k, n in sizes.items() if k not in self.bufs or self.bufs[k].numel() < n}
        if not grow: return
        for m in self.models: m._drain()
        for k in grow: self.bufs.pop(k, None)
        if any(d.type == "cuda" for d, _ in grow): torch.cuda.empty_cache()
        for k, n in grow.items(): self.bufs[k] = torch.empty(n, dtype=torch.uint8, device=k[0])
        for m in self.models:
            for g in m.groups:
                if (g.device, g.buf) in grow and hasattr(g, "items"): m._attach(g)
            m.armed = [False] * len(m.armed)

    def take(self, model):
        if self.owner is not None and self.owner is not model:
            self.owner._drain()
            if model.mode == "prefetch": model.armed, model.pos = [False] * len(model.order), 0
        self.owner = model


def upload_file(path, device="cuda", align=256):
    """a file's bytes, and 16 zero bytes after them, as a uint8 tensor on device (a reference for load_model's refs,
    and the storage of load_plain's parameters).  For a safetensors file the bytes are placed so that its data section
    starts on an align-byte boundary, so the tensors load_plain views are aligned like ordinary allocations (cuBLAS
    picks its kernels by pointer alignment: misaligned weights give different, though equally valid, rounding)."""
    with _phase("read"): host = read_file(path)
    n, shift = host.numel(), 0
    if path.endswith(".safetensors") and n >= 8:
        start = 8 + struct.unpack_from("<Q", memoryview(host.numpy()), 0)[0]; shift = (-start) % align
    big = torch.empty(n + 16 + shift, dtype=torch.uint8, device=device)
    t = big[shift:]
    with _phase("h2d"): t[:n].copy_(host); t[n:].zero_()
    return t


def load_plain(model_dir, files, device="cuda", model=None):
    """the model of model_dir with its parameters as views into its safetensors files' bytes already in GPU memory
    (files: {path: upload_file(path)}), so that those bytes can be the reference of fine-tunes at the same time"""
    from transformers import AutoConfig, AutoModelForCausalLM
    device = _dev(device)
    if model is None:
        with params_on_meta(), _phase("build"):
            cfg = AutoConfig.from_pretrained(model_dir)
            try: model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
            except TypeError: model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
    model.eval(); views = {}
    for path, t in files.items():
        hlen, = struct.unpack("<Q", t[:8].cpu().numpy().tobytes()); hdr = json.loads(t[8:8 + hlen].cpu().numpy().tobytes())
        hdr.pop("__metadata__", None)
        for k, v in hdr.items():
            a, b = 8 + hlen + v["data_offsets"][0], 8 + hlen + v["data_offsets"][1]; dt = DTYPES[v["dtype"]]
            raw = t[a:b]
            if raw.data_ptr() % 16: raw = raw.clone()            # not 16-byte aligned: a copy (see upload_file)
            views[k] = raw.view(dt).view(v["shape"])
    for n, p in model.named_parameters(remove_duplicate=False):
        if n not in views: continue
        mod, attr = n.rsplit(".", 1) if "." in n else ("", n)
        setattr(model.get_submodule(mod), attr, nn.Parameter(views[n], requires_grad=False))
    if model.config.tie_word_embeddings: model.tie_weights()
    missing = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if missing: raise KeyError(f"not in the files: {missing[:3]}")
    for m in model.modules():
        for k_, b in list(m._buffers.items()):
            if b is not None and b.device != device: m._buffers[k_] = b.to(device)
    return model


def split_layers(layer_bytes, first_bytes, last_bytes, devs, share=0.7):
    """The device of each layer (in order) when a model is spread over devs: what each device holds is balanced, the
    coded layers counted at about their compressed share, the embedding (first_bytes, on the first device) and the
    output head (last_bytes, on the last) each with a buffer to decode it into.  Each layer goes to the device its
    middle falls on, so that a near tie (the last device's few extra bytes of norm) does not move a whole layer."""
    total = sum(layer_bytes) * share + (first_bytes + last_bytes) * (1 + share)
    acc, k, out = first_bytes * (1 + share), 0, []
    for b in layer_bytes:
        while k < len(devs) - 1 and acc + b * share / 2 >= total * (k + 1) / len(devs): k += 1
        out.append(devs[k]); acc += b * share
    return out


def load_model(model_dir, archive_paths, device="cuda", refs=None, group_layers=1, keep_below=1 << 20, prefetch=False,
               device_map=None, pool=None, model=None, compressed_layers=None, gpu_budget=None, verify=True):
    """A transformers causal LM (config from model_dir) whose weights are decoded from the archives (one per safetensors
    shard, in any order) just before each layer runs.  group_layers layers are decoded together (a bigger decode keeps
    more of the GPU busy, at the cost of a bigger shared buffer).  prefetch: decode each layer while the previous one
    computes, "fast" or "compact" (True: "fast"; see CompressedModel.enable_prefetch).  Tensors outside the layers
    smaller than keep_below bytes are decoded once and kept.  device_map: a list of devices to spread the layers over
    (balanced by bytes; the embedding on the first, the output head on the last); default [device].  refs: for
    archives made given a reference, {archive path: uint8 tensor of the reference's bytes and 16 more, on the device
    of the layers it holds} (a single device then).  pool: a BufferPool shared with other models loaded with it, which
    then run one at a time (fine-tunes of one base: one set of buffers for all).  model: an already-built model
    (parameters on meta) instead.

    The dial, for when only part of the model has to be compressed to fit: compressed_layers=C keeps C decoder layers
    compressed (decoded as they run, as above) and decodes the others once at load, keeping them as resident bfloat16
    (CompressedModel.keep_decoded); the C compressed layers are spread evenly over the depth (so that with prefetch
    each decode has the compute of the decoded layers between it and the next to hide behind).  Default (None): all
    of them.  The embedding and the output head stay compressed either way.  Or gpu_budget=BYTES picks C: the fewest
    compressed layers (the most kept decoded, the fastest) for which the weights' GPU memory, as model.cmx.gpu_bytes()
    counts it (compressed bytes, tensors kept decoded and the pool's buffers, with this prefetch setting), is at most
    BYTES; it raises ValueError if even C = all layers does not fit.  The count is in decode groups (layers for
    group_layers=1).  model.cmx.compressed_layers is the count used and model.cmx.decoded_layers the (first) layer
    numbers of the groups kept decoded.  On several devices the layers are balanced as if all were compressed.

    verify (default): as cmx d does, every archive's reference fingerprint and every segment's stored check are
    verified before the model is returned (each group is decoded once at load for it, and copied to the host), so a
    corrupt archive or a wrong reference raises ValueError instead of giving wrong weights.  verify=False skips that."""
    from transformers import AutoConfig, AutoModelForCausalLM
    devs = [_dev(d) for d in (device_map or [device])]
    if refs and len(devs) > 1: raise ValueError("archives made given a reference: one device only")
    if model is None:
        config = AutoConfig.from_pretrained(model_dir)
        with params_on_meta(), _phase("build"):
            try: model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
            except TypeError: model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)   # transformers < 4.56
    model.eval()
    archives = [Archive(p, None, (refs or {}).get(p), verify=verify) for p in archive_paths]
    where = {name: a for a in archives for name in a.tensors}
    nbytes = lambda n: where[n].tensors[n][3] - where[n].tensors[n][2]
    # parameters by object (tied ones have several names), each with the name the archives store it under
    names = {}
    for n, p in model.named_parameters(remove_duplicate=False): names.setdefault(id(p), (p, []))[1].append(n)
    layer_re = re.compile(r"^(.*\.layers)\.(\d+)\.")
    srcs = []
    for p, ns in names.values():
        src = next((n for n in ns if n in where), None)
        if src is None: raise KeyError(f"no archive holds {ns[0]}")
        srcs.append((src, ns))
    # devices: layers balanced by bytes, the embedding (and anything tied to it) on the first, the rest on the last
    layer_of = lambda n: int(layer_re.match(n).group(2)) if layer_re.match(n) else None
    lbytes = {}
    for src, _ in srcs:
        if layer_of(src) is not None: lbytes[layer_of(src)] = lbytes.get(layer_of(src), 0) + nbytes(src)
    first = {src for src, ns in srcs if layer_of(src) is None and any("embed" in n for n in ns)}
    last = sum(nbytes(s) for s, _ in srcs if layer_of(s) is None and s not in first)
    ldev = dict(zip(sorted(lbytes), split_layers([lbytes[i] for i in sorted(lbytes)],
                                                 sum(nbytes(s) for s in first), last, devs)))
    dev_of = lambda src: ldev[layer_of(src)] if layer_of(src) is not None else (devs[0] if src in first else devs[-1])
    keyed, resident_items = {}, []
    for src, ns in srcs:
        m = layer_re.match(src)
        if m: key = ("layers", m.group(1), int(m.group(2)) // group_layers, str(dev_of(src)))
        elif nbytes(src) >= keep_below: key = ("module", src.rsplit(".", 1)[0])
        else: resident_items.append((src, ns)); continue
        keyed.setdefault(key, []).append((src, ns))
    groups, hooked, resident = [], {}, []    # hooked: module name -> the groups its pre-hook decodes
    for key, items in keyed.items():
        g = Group([(where[src], src) for src, _ in items], dev_of(items[0][0])); g.items = items; groups.append(g)
        if key[0] == "layers": g.layer = min(layer_of(src) for src, _ in items)
        if key[0] == "layers": owners = [f"{key[1]}.{min(layer_of(src) for src, _ in items)}"]
        else: owners = sorted({n.rsplit(".", 1)[0] for _, ns in items for n in ns})    # tied: every module using it
        for o in owners: hooked.setdefault(o, []).append(g)
    if verify:                                   # each group decoded once and checked, before any of it is used
        # the checks (on the host) of up to 8 groups run on other threads while the next groups decode
        with ThreadPoolExecutor(8) as ex:
            pend = []
            for g in groups:
                t = torch.empty(g.size + 16, dtype=torch.uint8, device=g.device)
                with _on(g.device):
                    with _phase("decode"): g.decode(t)
                    with _phase("check"): h = g.to_host(t)   # waits for the decode, copies it to the host
                pend.append(ex.submit(g.check_host, h)); del t
                if len(pend) >= 8:
                    with _phase("check"): pend.pop(0).result()
            with _phase("check"):
                for f in pend: f.result()
    cm = CompressedModel(model, archives, groups, resident, hooked, pool)
    for g in groups: cm._attach(g)
    cm.resident_errors = 0
    for src, ns in resident_items:
        g = Group([(where[src], src)], dev_of(src)); t = torch.empty(g.size, dtype=torch.uint8, device=dev_of(src))
        with _phase("decode"): g.decode(t); cm.resident_errors |= g.errors()
        if verify:
            with _phase("check"): g.verify(t)
        views = g.views(t); g.release()
        prm = nn.Parameter(views[src], requires_grad=False)
        for n in ns:
            mod, attr = n.rsplit(".", 1) if "." in n else ("", n)
            setattr(model.get_submodule(mod), attr, prm)
        resident.append((src, t))
    # buffers (rotary inv_freq, ...) were computed on the host: to each module's device (the first for the rest)
    for name, m in model.named_modules():
        d = ldev.get(layer_of(name + ".")) if layer_of(name + ".") is not None else devs[0]
        for k_, b in list(m._buffers.items()):
            if b is not None and b.device != d: m._buffers[k_] = b.to(d)
    if len(devs) > 1:                            # move each module's inputs to its device
        def mover(d):
            return lambda mod, args, kwargs: (_to(args, d), _to(kwargs, d))
        for name, m in model.named_modules():
            own = next(m.parameters(recurse=False), None)
            li = layer_of(name + ".")
            if li is not None and name.endswith(f".layers.{li}"): d = ldev[li]
            elif own is not None: d = own.device
            else: continue
            cm.hooks.append(m.register_forward_pre_hook(mover(d), with_kwargs=True))
    model.cmx = cm
    cm.layer_groups = sorted((g for g in groups if hasattr(g, "layer")), key=lambda g: (g.layer, str(g.device)))
    cm.compressed_layers, cm.decoded_layers, order = len(cm.layer_groups), [], None
    with _phase("schedule"):                     # the dial, and decoding ahead (one traced forward pass)
        if compressed_layers is not None or gpu_budget is not None:
            order = _dial(cm, model, compressed_layers, gpu_budget, prefetch)
        if prefetch and cm.groups: cm.enable_prefetch("fast" if prefetch is True else prefetch, order=order)   # none left: all kept decoded
    return model
