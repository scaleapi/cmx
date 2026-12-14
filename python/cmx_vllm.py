"""cmx weights in vLLM: a model loader (load_format="cmx") whose models keep their weights compressed in GPU memory and
decode each layer just before it runs, as python/cmx_torch.py does for transformers.

    import cmx_vllm                                  # registers the loader (in the process that loads the model:
                                                     # VLLM_ENABLE_V1_MULTIPROCESSING=0, or a vLLM plugin)
    llm = LLM(model=MODEL_DIR, load_format="cmx",
              model_loader_extra_config={"archives": ARC_DIR, "prefetch": "compact"})

The model is built with its parameters on the meta device (no memory); each vLLM parameter is then a view into a
decode buffer: vLLM's fused weights (qkv_proj = q, k and v; gate_up_proj = gate and up, stacked by rows) are the
archive's tensors decoded one after another.  A forward pre-hook on each decoder layer decodes it; the output head,
which vLLM applies through its logits processor without calling it, is decoded by a hook on the logits processor.
"prefetch": None (decode each layer when it runs), "compact" or "fast" (see cmx_torch.CompressedModel.enable_prefetch).
In a CUDA graph the decode kernels are captured with the layers (the hooks launch them on the capturing stream).

Tensor parallelism: each rank attaches its own archives, made from the shards vLLM itself saves for that rank
(bench/save_tp_shards.py: vLLM's sharded-state files model-rank-R-part-P.safetensors, its own parameter names, each
compressed to model-rank-R-part-P.cmx); the archives directory holds every rank's.

For `vllm serve` (several processes), install the entry point vllm.general_plugins: cmx = cmx_vllm:register, so
that every process imports this module (bench/goodput_bench.py does it in a job).
"""
import glob, os, re
import torch
import torch.nn as nn
import cmx_torch
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader

FUSED = {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "gate_up_proj": ("gate_proj", "up_proj")}
LAYER = re.compile(r"^(.*\.layers)\.(\d+)\.")


RANKED = re.compile(r"model-rank-(\d+)-part-\d+\.cmx$")


def register():
    """vLLM general-plugin entry point: importing this module registers the loader"""


def sources(vname):
    """the archive tensor(s) of a vLLM parameter: a name, or a tuple of names stacked by rows"""
    mod, attr = vname.rsplit(".", 1)
    parent, leaf = mod.rsplit(".", 1) if "." in mod else ("", mod)
    if leaf in FUSED: return tuple(f"{parent}.{x}.{attr}" if parent else f"{x}.{attr}" for x in FUSED[leaf])
    return vname


def attach(model, archive_paths, device, prefetch=None, keep_below=1 << 20, pool=None, cyclic=True, compressed_layers=None,
           verify=True):
    """points a vLLM model's parameters (on meta) at decode buffers for the archives; returns model.cmx.
    compressed_layers: keep only that many decoder layers compressed, spread over the depth, and the others decoded
    once (cmx_torch.load_model's dial; default all compressed).  cyclic=False when the forward runs in a CUDA graph.
    verify: every segment's stored check (and the reference's fingerprint) verified at load, as in load_model"""
    archives = [cmx_torch.Archive(p, None, verify=verify) for p in archive_paths]
    where = {n: a for a in archives for n in a.tensors}
    names = {}
    for n, p in model.named_parameters(remove_duplicate=False): names.setdefault(id(p), (p, []))[1].append(n)
    keyed, resident = {}, []
    for p, ns in names.values():
        src = next((n for n in ns if n in where), None) or \
            next((sources(n) for n in ns if all(x in where for x in (sources(n) if isinstance(sources(n), tuple) else (sources(n),)))), None)
        if src is None: raise KeyError(f"no archive holds {ns[0]} ({sources(ns[0])})")
        srcs = src if isinstance(src, tuple) else (src,)
        nb = sum(where[x].tensors[x][3] - where[x].tensors[x][2] for x in srcs)
        if nb != p.numel() * p.element_size():
            raise ValueError(f"{ns[0]}: {tuple(p.shape)} in vLLM, {nb} bytes in the archives (padded vocabulary?)")
        dts = {cmx_torch.DTYPES[where[x].tensors[x][0]] for x in srcs}
        if dts != {p.dtype}:     # same size is not enough: bfloat16 archives under dtype="half" would load as bfloat16
            raise ValueError(f"{ns[0]}: {p.dtype} in vLLM, {', '.join(map(str, dts))} in the archives (set dtype to match)")
        item = (src, ns, tuple(p.shape)) if isinstance(src, tuple) else (src, ns)
        m = LAYER.match(srcs[0])
        if m: key = ("layer", int(m.group(2)))
        elif nb >= keep_below: key = ("module", srcs[0].rsplit(".", 1)[0])
        else: resident.append(item); continue
        keyed.setdefault(key, []).append(item)
    groups, hooked, by_key = [], {}, {}
    def order(k):                                # the embedding, the layers in order, the rest (the output head)
        return (0, 0, "") if k[0] == "module" and "embed" in k[1] else ((1, k[1], "") if k[0] == "layer" else (2, 0, k[1]))
    for key in sorted(keyed, key=order):
        items = sorted(keyed[key], key=lambda it: it[1][0])
        flat = [x for it in items for x in (it[0] if isinstance(it[0], tuple) else (it[0],))]
        g = cmx_torch.Group([(where[x], x) for x in flat], device); g.items = items; groups.append(g); by_key[key] = g
        if key[0] == "layer": g.layer = key[1]
        if key[0] == "layer": owners = [f"{LAYER.match(flat[0]).group(1)}.{key[1]}"]
        else:
            owners = set()
            for it in items:
                for n in it[1]:
                    mod = n.rsplit(".", 1)[0]
                    owners.add("logits_processor" if mod.split(".")[-1] == "lm_head" and hasattr(model, "logits_processor") else mod)
            owners = sorted(owners)
        for o in owners: hooked.setdefault(o, []).append(g)
    if verify:                                   # each group decoded once and checked before it is used
        for g in groups:
            t = torch.empty(g.size + 16, dtype=torch.uint8, device=g.device)
            with cmx_torch._on(g.device): g.decode(t); g.verify(t)
            del t
    cm = cmx_torch.CompressedModel(model, archives, groups, [], hooked, pool)
    for g in groups: cm._attach(g)
    cm.resident_errors = 0
    for item in resident:
        src, ns = item[0], item[1]
        srcs = src if isinstance(src, tuple) else (src,)
        g = cmx_torch.Group([(where[x], x) for x in srcs], device); g.items = [item]
        t = torch.empty(g.size, dtype=torch.uint8, device=device); g.decode(t); cm.resident_errors |= g.errors()
        if verify: g.verify(t)
        _attach_to(cm, g, t); cm.resident.append((srcs[0], t)); g.release()
    model.cmx = cm
    cm.layer_groups = [by_key[k] for k in sorted(k for k in by_key if k[0] == "layer")]
    cm.compressed_layers, cm.decoded_layers = len(cm.layer_groups), []
    if compressed_layers is not None:
        cmx_torch._dial(cm, model, compressed_layers, None, None)
        by_key = {k: g for k, g in by_key.items() if g in cm.groups}
    if prefetch:
        emb = [g for k, g in by_key.items() if k[0] == "module" and "embed" in k[1]]
        lay = [by_key[k] for k in sorted(k for k in by_key if k[0] == "layer")]
        rest = [g for k, g in by_key.items() if k[0] == "module" and "embed" not in k[1]]
        tied = [g for g in emb if any(g in hooked.get(o, []) for o in ("logits_processor",))]
        # in a CUDA graph (not cyclic) an untied output head stays out of the order and is decoded when the logits
        # processor runs: vLLM captures and runs forwards without the logits, which would leave the order at the head,
        # and the next forward's embedding would then wait on decodes started outside the graph being captured
        tail = [] if (not cyclic and rest) else (rest or tied)
        enabled = cm.enable_prefetch(prefetch, order=emb + lay + tail)
        if enabled and not cyclic: cm.ahead[-1] = False      # no decode started after the last group (inside a CUDA graph)
    return cm


def _cuda_graphs(vllm_config, model_config):
    """whether vLLM will capture the forward in CUDA graphs: then a decode must not be started ahead past the end of
    the forward (cyclic=False)"""
    if getattr(model_config, "enforce_eager", False): return False
    mode = getattr(getattr(vllm_config, "compilation_config", None), "cudagraph_mode", None)
    if mode is None: return True
    return getattr(mode, "name", str(mode)).upper() not in ("NONE", "CUDAGRAPHMODE.NONE")


def _attach_to(cm, g, buf):
    """like CompressedModel._attach, into a given buffer (a tensor kept decoded)"""
    keep = cm.buffer
    cm.buffer = lambda gr: buf
    try: cm._attach(g)
    finally: cm.buffer = keep


@register_model_loader("cmx")
class CmxModelLoader(BaseModelLoader):
    """load_format="cmx"; model_loader_extra_config: {"archives": directory of SHARD.cmx, "prefetch": None | "compact"
    | "fast", "cyclic": default False when vLLM runs the forward in CUDA graphs (not enforce_eager), True otherwise,
    "compressed_layers": None (all) | count, "verify": True}"""
    def download_model(self, model_config): pass

    def load_weights(self, model, model_config):
        raise NotImplementedError("the cmx loader attaches the weights in load_model")

    def load_model(self, vllm_config, model_config, prefix=""):
        extra = dict(self.load_config.model_loader_extra_config or {})
        arcs = sorted(glob.glob(os.path.join(extra["archives"], "*.cmx")))
        if not arcs: raise FileNotFoundError(f"no .cmx archives in {extra['archives']}")
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        tp, ranked = get_tensor_model_parallel_world_size(), [a for a in arcs if RANKED.search(os.path.basename(a))]
        if tp > 1 or ranked:                       # this rank's archives (of vLLM's own per-rank shards)
            r = get_tensor_model_parallel_rank()
            arcs = [a for a in ranked if int(RANKED.search(os.path.basename(a)).group(1)) == r]
            if not arcs: raise FileNotFoundError(f"tensor parallel size {tp}: no model-rank-{r}-part-*.cmx in {extra['archives']} "
                                                 "(bench/save_tp_shards.py makes them)")
        dev = cmx_torch._dev(vllm_config.device_config.device)
        old = torch.get_default_dtype(); torch.set_default_dtype(model_config.dtype)
        try:
            with dev, cmx_torch.params_on_meta():          # buffers (rotary caches) for real, parameters on meta
                model = self.create_model(vllm_config=vllm_config, model_config=model_config, prefix=prefix)
        finally: torch.set_default_dtype(old)
        attach(model, arcs, dev, extra.get("prefetch"), cyclic=extra.get("cyclic", not _cuda_graphs(vllm_config, model_config)),
               compressed_layers=extra.get("compressed_layers"), verify=extra.get("verify", True))
        from vllm.model_executor.model_loader import base_loader
        pwal = getattr(base_loader, "process_weights_after_loading", None)
        if pwal is None:
            from vllm.model_executor.model_loader.utils import process_weights_after_loading as pwal
        pwal(model, model_config, dev)              # vLLM's own post-load step (attention scales, ...)
        model.cmx.check_views()
        moved = [n for n, p in model.named_parameters() if p.device.type == "meta"]
        if moved: raise RuntimeError(f"parameters left on meta: {moved[:3]}")
        return model.eval()
