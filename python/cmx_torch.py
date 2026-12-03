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
import bisect, contextlib, ctypes, json, os, re, struct
import torch
import torch.nn as nn

HDR, REC = 48, 48                       # BFR8 header and segment record sizes (bf16ref.c HDR7, SEGREC7)
K_RAW, K_ALONE, K_REF = 255, 1, 2
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64, "I64": torch.int64,
          "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool}
ALIGN = 256

_lib = None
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
        L.cmxg_errors.argtypes = [P]; L.cmxg_errors.restype = ctypes.c_uint
        L.cmxg_free.argtypes = [P]
        _lib = L
    return _lib


class Archive:
    """One cmx archive of a safetensors file, held in GPU memory (dev: uint8, its bytes and 16 more)."""
    def __init__(self, path, device="cuda", ref=None):
        data = open(path, "rb").read()
        if len(data) < HDR or data[:4] != b"BFR8": raise ValueError(f"{path}: not a BFR8 archive (cmx c writes BFR8 by default)")
        self.sw, lanes = struct.unpack_from("<IB", data, 40)
        if lanes != 32: raise ValueError(f"{path}: {lanes} lanes; the GPU decodes archives with 32 lanes (cmx c -l 32, the default)")
        self.olen, self.rlen, _ = struct.unpack_from("<3Q", data, 8); ns, = struct.unpack_from("<I", data, 32)
        hasref = data[7] != 0
        if hasref and ref is None: raise ValueError(f"{path} was made given a reference (--ref): pass ref, the reference's bytes on the GPU")
        if ref is not None and ref.numel() < self.rlen + 16: raise ValueError("ref must hold the reference's bytes and 16 more")
        self.ref = ref if hasref else None
        body, pos, self.segs = HDR + ns * REC, 0, []
        for k in range(ns):
            kind = data[HDR + k * REC]; off, ln, roff, outlen, _ = struct.unpack_from("<5Q", data, HDR + k * REC + 8)
            if off != pos or (kind not in (K_RAW, K_ALONE, K_REF)): raise ValueError(f"{path}: corrupt archive (segment {k})")
            self.segs.append((kind, off, ln, roff, body, outlen)); body += outlen; pos += ln
        if body != len(data) or pos != self.olen: raise ValueError(f"{path}: corrupt archive (length)")
        self.starts = [s[1] for s in self.segs]
        self.host, self.path = data, path
        hlen, = struct.unpack("<Q", self.raw(0, 8)); hdr = json.loads(self.raw(8, hlen))
        hdr.pop("__metadata__", None)
        self.tensors = {k: (v["dtype"], v["shape"], 8 + hlen + v["data_offsets"][0], 8 + hlen + v["data_offsets"][1]) for k, v in hdr.items()}
        self.dev = torch.empty(len(data) + 16, dtype=torch.uint8, device=device)
        self.dev[:len(data)].copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8)); self.dev[len(data):].zero_()

    def raw(self, off, n):
        """bytes [off, off + n) of the original file, which must lie in raw segments (the safetensors header does)"""
        out, end = b"", off + n
        while off < end:
            i = bisect.bisect_right(self.starts, off) - 1; kind, so, ln, _, ain, _ = self.segs[i]
            if kind != K_RAW: raise ValueError("not in a raw segment")
            m = min(end, so + ln) - off; out += self.host[ain + off - so: ain + off - so + m]; off += m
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


class Group:
    """Tensors (archive, name) decoded together into one buffer, each at an offset aligned to ALIGN bytes."""
    def __init__(self, items):
        self.layout, by_arc, self.copies, off = {}, {}, [], 0
        for arc, name in items:
            dt, shape, a, b = arc.tensors[name]; self.layout[name] = (off, b - a, DTYPES[dt], shape)
            for kind, so, ln, roff, ain, alen in arc.segments(a, b):
                d = off + so - a
                if kind == K_RAW: self.copies.append((arc, d, ain, ln))
                else: by_arc.setdefault(id(arc), (arc, []))[1].append((kind, ln, d, roff, ain, alen))
            off += (b - a + ALIGN - 1) // ALIGN * ALIGN
        self.size, self.plans = off, []
        for arc, segs in by_arc.values():
            n = len(segs); A = lambda j: (ctypes.c_uint64 * n)(*[s[j] for s in segs])
            g, msg = ctypes.c_void_p(), ctypes.create_string_buffer(256)
            ref = arc.ref.data_ptr() if arc.ref is not None else None
            if lib().cmxg_prepare(arc.dev.data_ptr(), arc.dev.numel() - 16, ref, arc.rlen if ref else 0, arc.sw, n,
                                  (ctypes.c_int * n)(*[s[0] for s in segs]), A(1), A(2), A(3), A(4), A(5), ctypes.byref(g), msg, 256):
                raise RuntimeError(f"{arc.path}: {msg.value.decode()}")
            self.plans.append((arc, g))         # arc kept: the plan reads its GPU memory

    def decode(self, buf):
        """decodes into buf (uint8, at least size bytes, on the archives' device) on the current stream, without waiting"""
        stream = torch.cuda.current_stream(buf.device).cuda_stream if buf.is_cuda else None
        msg = ctypes.create_string_buffer(256)
        for arc, g in self.plans:
            if lib().cmxg_decode(g, buf.data_ptr(), stream, msg, 256): raise RuntimeError(f"{arc.path}: {msg.value.decode()}")
        for arc, d, ain, ln in self.copies: buf[d:d + ln].copy_(arc.dev[ain:ain + ln])

    def errors(self):
        """waits for the GPU; the error bits of the decodes so far (0: all good)"""
        e = 0
        for _, g in self.plans: e |= lib().cmxg_errors(g)
        return e

    def views(self, buf):
        return {k: buf[o:o + n].view(dt).view(shape) for k, (o, n, dt, shape) in self.layout.items()}

    def __del__(self):
        for _, g in getattr(self, "plans", []):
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


class CompressedModel:
    """What load_model attached to the model (model.cmx): the archives, the groups, the shared buffer, the hooks."""
    def __init__(self, archives, groups, resident, buf, hooks):
        self.archives, self.groups, self.resident, self.buf, self.hooks = archives, groups, resident, buf, hooks

    def errors(self):
        e = 0
        for g in self.groups + [r[0] for r in self.resident]: e |= g.errors()
        return e

    def gpu_bytes(self):
        """GPU memory held for the weights: the archives, the shared buffer and the tensors kept decoded"""
        return sum(a.dev.numel() for a in self.archives) + self.buf.numel() + sum(r[1].numel() for r in self.resident)


def load_model(model_dir, archive_paths, device="cuda", refs=None, group_layers=1, keep_below=1 << 20, model=None):
    """A transformers causal LM (config from model_dir) whose weights are decoded from the archives (one per safetensors
    shard, in any order) just before each layer runs.  group_layers layers are decoded together (a bigger decode keeps
    more of the GPU busy, at the cost of a bigger shared buffer).  Tensors outside the layers smaller than keep_below
    bytes are decoded once and kept.  refs: for archives made given a reference, {archive path: uint8 GPU tensor of
    the reference's bytes and 16 more}.  model: an already-built model (parameters on the meta device) instead."""
    from transformers import AutoConfig, AutoModelForCausalLM
    device = torch.device(device)
    if model is None:
        config = AutoConfig.from_pretrained(model_dir)
        with params_on_meta():
            try: model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
            except TypeError: model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)   # transformers < 4.56
    for m in model.modules():                   # buffers (rotary inv_freq, ...) were computed for real: move them
        for k, b in list(m._buffers.items()):
            if b is not None and b.device != device: m._buffers[k] = b.to(device)
    model.eval()
    archives = [Archive(p, device, (refs or {}).get(p)) for p in archive_paths]
    where = {name: a for a in archives for name in a.tensors}
    # parameters by object (tied ones have several names), each with the name the archives store it under
    names = {}
    for n, p in model.named_parameters(remove_duplicate=False): names.setdefault(id(p), (p, []))[1].append(n)
    layer_re = re.compile(r"^(.*\.layers)\.(\d+)\.")
    keyed, resident_items = {}, []
    for p, ns in names.values():
        src = next((n for n in ns if n in where), None)
        if src is None: raise KeyError(f"no archive holds {ns[0]}")
        m = layer_re.match(src)
        if m: key = ("layers", m.group(1), int(m.group(2)) // group_layers)
        elif p.numel() * p.element_size() >= keep_below: key = ("module", src.rsplit(".", 1)[0])
        else: resident_items.append((src, ns)); continue
        keyed.setdefault(key, []).append((src, ns))
    groups, hooks, resident = [], [], []
    def attach(ns, tensor):
        prm = nn.Parameter(tensor, requires_grad=False)
        for n in ns:
            mod, attr = n.rsplit(".", 1) if "." in n else ("", n)
            setattr(model.get_submodule(mod), attr, prm)
    hooked = {}                                 # module name -> groups its pre-hook decodes
    for key, items in keyed.items():
        g = Group([(where[src], src) for src, _ in items]); groups.append((g, items, key))
    buf = torch.empty(max([g.size for g, _, _ in groups] + [ALIGN]), dtype=torch.uint8, device=device)
    for g, items, key in groups:
        views = g.views(buf)
        for src, ns in items: attach(ns, views[src])
        if key[0] == "layers": owners = [f"{key[1]}.{key[2] * group_layers}"]
        else: owners = sorted({n.rsplit(".", 1)[0] for _, ns in items for n in ns})    # tied: every module using it
        for o in owners: hooked.setdefault(o, []).append(g)
    for o, gs in hooked.items():
        def pre(mod, args, gs=gs):
            for g in gs: g.decode(buf)
        hooks.append(model.get_submodule(o).register_forward_pre_hook(pre))
    for src, ns in resident_items:
        g = Group([(where[src], src)]); t = torch.empty(g.size, dtype=torch.uint8, device=device); g.decode(t)
        attach(ns, g.views(t)[src]); resident.append((g, t))
    model.cmx = CompressedModel(archives, [g for g, _, _ in groups], resident, buf, hooks)
    return model
