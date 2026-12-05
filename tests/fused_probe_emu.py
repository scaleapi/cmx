#!/usr/bin/env python3
"""gpu/fused_probe.cu on the CPU emulator: the probe's checksums (modes 0 and 1, one block per work item and
persistent) must equal the checksum of what cmxg_decode writes, for a small tensor set coded alone and given a
reference, and mode 3 must write the same bytes.  Builds libcmxprobe_emu.so; needs ./cmx (make cmx) and torch.
    tests/fused_probe_emu.py ./cmx"""
import ctypes, os, subprocess, sys, tempfile
import torch
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CMX = sys.argv[1] if len(sys.argv) > 1 else "./cmx"
LIB = os.path.join(ROOT, "libcmxprobe_emu.so")
subprocess.run(["c++", "-std=c++20", "-O1", "-DBFR_GPU_EMU", "-I.", "-fPIC", "-shared", "-x", "c++", "-o", LIB, "gpu/fused_probe.cu",
                "-lm", "-lpthread"], check=True, cwd=ROOT)
os.environ["CMX_GPU_LIB"] = LIB
sys.path.insert(0, os.path.join(ROOT, "python"))
import cmx_torch
from safetensors.torch import save_file

L = cmx_torch.lib(); P, S = ctypes.c_void_p, ctypes.c_size_t
L.cmxp_weights.argtypes = [P, ctypes.c_int]; L.cmxp_weights.restype = ctypes.c_uint64
L.cmxp_probe.argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int, P, P, P, ctypes.c_char_p, S]
L.cmxp_checksum.argtypes = [P, ctypes.c_uint64, P, ctypes.c_char_p, S]
L.cmxp_take_sum.restype = ctypes.c_uint32
MSG = ctypes.create_string_buffer(256)
fails = 0
def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what, flush=True); fails += not ok

torch.manual_seed(0)
base = {f"layers.{i}.w": (torch.randn(48, 1000 + 37 * i) * 0.02).to(torch.bfloat16) for i in range(3)}
ft = {k: (v.float() + torch.randn(v.shape) * 0.002).to(torch.bfloat16) for k, v in base.items()}
with tempfile.TemporaryDirectory() as d:
    bp, fp = os.path.join(d, "base.safetensors"), os.path.join(d, "ft.safetensors")
    save_file(base, bp); save_file(ft, fp)
    subprocess.run([CMX, "c", bp, bp + ".cmx", "-s", "32"], check=True, capture_output=True)
    subprocess.run([CMX, "c", fp, fp + ".cmx", "-s", "32", "--ref", bp], check=True, capture_output=True)
    rb = open(bp, "rb").read(); ref = torch.zeros(len(rb) + 16, dtype=torch.uint8); ref[:len(rb)] = torch.frombuffer(bytearray(rb), dtype=torch.uint8)
    for label, path, r in (("alone", bp + ".cmx", None), ("given ref", fp + ".cmx", ref)):
        arc = cmx_torch.Archive(path, "cpu", r)
        g = cmx_torch.Group([(arc, n) for n in arc.tensors])
        (_, gp, _, _), = g.plans
        buf = torch.zeros(g.size, dtype=torch.uint8)
        check(L.cmxg_decode(gp, buf.data_ptr(), None, MSG, 256) == 0 and L.cmxg_errors(gp) == 0, f"{label}: cmxg_decode")
        L.cmxp_take_sum(); L.cmxp_checksum(buf.data_ptr(), g.size // 2, None, MSG, 256); want = L.cmxp_take_sum()
        kinds = [w for w in (0, 1) if L.cmxp_weights(gp, w)]
        check(len(kinds) >= 1, f"{label}: kinds {kinds}, weights {[L.cmxp_weights(gp, w) for w in kinds]}")
        b3 = torch.zeros_like(buf)
        for w in kinds: check(L.cmxp_probe(gp, w, 3, 0, None, b3.data_ptr(), None, MSG, 256) == 0, f"{label}: mode 3 kind {w}")
        check(L.cmxg_errors(gp) == 0 and torch.equal(b3, buf), f"{label}: mode 3 writes what cmxg_decode writes")
        for mode in (0, 1, 2):
            for nsm in (0, 1):
                L.cmxp_take_sum()
                for w in kinds: L.cmxp_probe(gp, w, mode, nsm, None, None, None, MSG, 256)
                got = L.cmxp_take_sum()
                if mode < 2: check(got == want and L.cmxg_errors(gp) == 0, f"{label}: mode {mode} nsm {nsm}: checksum {got:#x} (want {want:#x})")
                else: check(L.cmxg_errors(gp) == 0, f"{label}: mode 2 nsm {nsm} runs")
print("all ok" if not fails else f"{fails} failed"); sys.exit(1 if fails else 0)
