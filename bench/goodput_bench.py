#!/usr/bin/env python3
"""Goodput under a latency SLO in vLLM's OpenAI server: one configuration per run (plain bfloat16, FP8, CPU offload,
tensor parallel, or cmx through python/cmx_vllm.py), long random prompts arriving as a Poisson process at several
rates, measured with vLLM's own `vllm bench serve`.

    goodput_bench.py --model MODEL_DIR --label L --out RES.json [--tp N] [--quant fp8] [--cpu-offload-gb G]
                     [--arc ARC_DIR [--prefetch compact] [--compressed-layers C]]
                     [--input-len 8192] [--output-len 512] [--rates 0.125,0.25,0.5,1] [--seconds 180]

cmx needs the vLLM plugin entry point (vllm.general_plugins: cmx = cmx_vllm:register) installed, since the server
loads the model in other processes; cmx runs with full CUDA graphs (no torch.compile), the others with vLLM's
defaults.  For each rate, max(16, min(64, rate x seconds)) requests (fixed output length, --ignore-eos); the server's
KV cache size and load time are read from its log.  RES.json holds `vllm bench serve`'s results per rate (with every
request's TTFT and inter-token latencies, so goodput can be recomputed for any other SLO), and goodput (requests per
second meeting both bounds) for each SLO in --slos (ttft_ms:tpot_ms pairs), computed from those per-request latencies.
vLLM's own --goodput uses the second SLO in --slos, or the only one.  (Results saved by earlier versions of this
file hold only the summaries and the goodput computed from them.)"""
import argparse, json, os, re, shutil, signal, subprocess, sys, time, urllib.request

WHOLE_LOG_CHARS = 10**7            # read this much of the server log to find its KV-cache and load lines (all of it)
LOG_TAIL_CHARS = 3000              # server-log tail saved with an error
FIRST_ERROR_LINES = 12             # error lines quoted from anywhere in the log (a root cause is often far above the end)
BENCH_ERROR_CHARS = 2000           # end of a failed `vllm bench serve`'s output kept in the result
SERVER_STOP_GRACE_S = 120          # SIGTERM, then SIGKILL after this long
HEALTH_POLL_S = 5                  # seconds between health checks while the server loads
WARMUP_PROMPTS = 4
DROPPED_FIELDS = ("generated_texts",)                  # per-request outputs: large, and not needed to recompute goodput
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tp", type=int, default=1); ap.add_argument("--quant"); ap.add_argument("--cpu-offload-gb", type=float)
ap.add_argument("--arc"); ap.add_argument("--prefetch"); ap.add_argument("--compressed-layers", type=int)
ap.add_argument("--input-len", type=int, default=8192); ap.add_argument("--output-len", type=int, default=512)
ap.add_argument("--max-model-len", type=int); ap.add_argument("--gpu-mem", type=float, default=0.9)
ap.add_argument("--rates", default="0.125,0.25,0.5,1"); ap.add_argument("--seconds", type=float, default=180)
ap.add_argument("--min-prompts", type=int, default=16); ap.add_argument("--max-prompts", type=int, default=64)
ap.add_argument("--slos", default="5000:50,10000:100,20000:200"); ap.add_argument("--port", type=int, default=8371)
ap.add_argument("--load-timeout", type=float, default=3600); ap.add_argument("--run-timeout", type=float, default=1800)
a = ap.parse_args()
SLOS = [tuple(s.split(":")) for s in a.slos.split(",")]
if not SLOS or any(len(s) != 2 for s in SLOS): ap.error("--slos: comma-separated ttft_ms:tpot_ms pairs")
VLLM_SLO = SLOS[min(1, len(SLOS) - 1)]                 # the one vLLM's own --goodput reports
work = os.path.splitext(a.out)[0] + "_runs"; os.makedirs(work, exist_ok=True)
res = {"label": a.label, "args": vars(a), "rates": []}
def save(): json.dump(res, open(a.out, "w"), indent=1)
vllm = shutil.which("vllm") or "vllm"

cmd = [vllm, "serve", a.model, "--port", str(a.port), "--dtype", "bfloat16", "--seed", "0", "--served-model-name", "m",
       "--max-model-len", str(a.max_model_len or (a.input_len + a.output_len + 64)), "--gpu-memory-utilization", str(a.gpu_mem),
       "--tensor-parallel-size", str(a.tp)]
if a.quant: cmd += ["--quantization", a.quant]
if a.cpu_offload_gb: cmd += ["--cpu-offload-gb", str(a.cpu_offload_gb)]
if a.arc:
    cmd += ["--load-format", "cmx", "--model-loader-extra-config",
            json.dumps({"archives": a.arc, "prefetch": a.prefetch, "compressed_layers": a.compressed_layers}),
            "--compilation-config", json.dumps({"mode": 0, "cudagraph_mode": "FULL"})]
res["server_cmd"] = cmd
log = open(os.path.join(work, "server.log"), "w")
t0 = time.time()
srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
def stop():
    if srv.poll() is None:
        os.killpg(srv.pid, signal.SIGTERM)
        try: srv.wait(SERVER_STOP_GRACE_S)
        except subprocess.TimeoutExpired: os.killpg(srv.pid, signal.SIGKILL); srv.wait()
def tail(n=LOG_TAIL_CHARS):
    """the log's last n characters, after its first lines that name an error (a root cause is often far above the end)"""
    log.flush(); text = open(log.name, errors="replace").read()
    first = [l for l in text.splitlines() if re.search(r"Error|error:|Exception|Traceback", l)][:FIRST_ERROR_LINES]
    return ("first error lines:\n" + "\n".join(first) + "\n...\n" if first else "") + text[-n:]
ok = False
while time.time() - t0 < a.load_timeout:
    if srv.poll() is not None: break
    try: urllib.request.urlopen(f"http://localhost:{a.port}/health", timeout=HEALTH_POLL_S).read(); ok = True; break
    except Exception: time.sleep(HEALTH_POLL_S)
res["load_s"] = time.time() - t0
text = tail(WHOLE_LOG_CHARS)
m = re.findall(r"GPU KV cache size: ([\d,]+) tokens", text); res["kv_cache_tokens"] = int(m[-1].replace(",", "")) if m else None
m = re.findall(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", text)
res["max_concurrency"] = float(m[-1][1]) if m else None
m = re.findall(r"Model loading took ([\d.]+) Gi?B", text); res["model_load_gib"] = float(m[-1]) if m else None
if not ok:
    res["error"] = "server did not start"; res["server_log_tail"] = tail(); save(); stop(); sys.exit(1)
print({k: res[k] for k in ("load_s", "kv_cache_tokens", "max_concurrency", "model_load_gib")}, flush=True); save()

def bench(rate, n, name):
    c = [vllm, "bench", "serve", "--backend", "vllm", "--base-url", f"http://localhost:{a.port}", "--model", "m",
         "--tokenizer", a.model, "--dataset-name", "random", "--random-input-len", str(a.input_len),
         "--random-output-len", str(a.output_len), "--ignore-eos", "--num-prompts", str(n), "--seed", "0",
         "--request-rate", str(rate), "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99",
         "--goodput", f"ttft:{VLLM_SLO[0]}", f"tpot:{VLLM_SLO[1]}",
         "--save-result", "--save-detailed", "--result-dir", work, "--result-filename", name]
    t = time.time()
    try: p = subprocess.run(c, capture_output=True, text=True, timeout=a.run_timeout)
    except subprocess.TimeoutExpired:                  # kept as a result: this configuration cannot serve n requests in time
        return {"rate": rate, "request_rate": rate, "error": f"timed out: {n} requests not done in {a.run_timeout:.0f} s", "timeout": True, "s": time.time() - t}
    f = os.path.join(work, name)
    if p.returncode or not os.path.exists(f): return {"rate": rate, "error": (p.stdout + p.stderr)[-BENCH_ERROR_CHARS:], "s": time.time() - t}
    return json.load(open(f)) | {"wall_s": time.time() - t}

def goodput(r, ttft_ms, tpot_ms):
    """requests per second (over the run's duration) with TTFT <= ttft_ms and mean time per output token after the
    first <= tpot_ms, from the per-request latencies"""
    tt, itl, outl, dur = r.get("ttfts") or [], r.get("itls") or [], r.get("output_lens") or [], r.get("duration")
    good = 0
    for i, t in enumerate(tt):
        if t is None or not outl or outl[i] <= 0: continue
        tpot = (sum(itl[i]) / max(1, len(itl[i]))) if itl and itl[i] else 0.0
        good += t * 1e3 <= ttft_ms and tpot * 1e3 <= tpot_ms
    return good / dur if dur else None

try:
    w = bench(float("inf"), WARMUP_PROMPTS, "warmup.json"); res["warmup_ok"] = "error" not in w
    for rate in [float(x) for x in a.rates.split(",")]:
        n = max(a.min_prompts, min(a.max_prompts, round(rate * a.seconds)))
        r = bench(rate, n, f"rate{rate}.json")
        keep = {k: v for k, v in r.items() if k not in DROPPED_FIELDS}
        keep["num_prompts"] = n
        if "error" not in r:
            keep["goodput"] = {f"{t}:{o}": goodput(r, float(t), float(o)) for t, o in SLOS}
        res["rates"].append(keep); save(); print({k: keep.get(k) for k in ("request_rate", "num_prompts", "request_throughput",
                                                                         "median_ttft_ms", "median_tpot_ms", "goodput", "error")}, flush=True)
        if r.get("timeout"): break                     # higher rates would only take longer
finally:
    stop(); res["done"] = True; save()
