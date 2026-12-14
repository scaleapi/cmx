#!/usr/bin/env python3
"""The GPU jobs' results as tables: one TSV per kind, each starting with a comment block (# lines: cmx-oss commit,
GPU, driver) and a header row.

    results_to_tsv.py OUT_DIR RAW_DIR [RAW_DIR ...]

A RAW_DIR is one job's results: files named <tag>_<label> (the JSON each bench wrote, or sizes.tsv) and notes.txt (the
job's notes; its "start" note names the GPU, driver and commit).  The model of
a job is its tag's prefix (l8, q14, qwq, g32, g70, hs, ...); the last column of every table, run, is the tag itself
(l8 and l8b are two jobs on the same model).  Writes, for the jobs that have them:

  tok_s.tsv     transformers decode throughput: system, decode-ahead mode, batch; median, min, max of the timed reps;
                status "oom" (and no throughput) for a batch that ran out of GPU memory
  load.tsv      load time per system, decode-ahead mode and condition (warm: median of the warm loads, cold: page cache
                dropped), with the median of each phase (read, check, h2d, parse, decode, build, schedule, other)
  memory.tsv    transformers weights in GPU memory, peak, KV capacity; vLLM KV-cache tokens
  sizes.tsv     archive bytes per -s (lanes 16: BFR7, no sub-streams), alone and given the base, as % of bf16
  ref_load.tsv  a fine-tune loaded given its base already in GPU memory: load (verify on, off), decode pass and
                transcode GB/s
  goodput.tsv   vLLM serving per configuration and request rate: latencies, throughput, goodput per SLO
  decode.tsv    the decode kernel alone (no model): GB/s of bf16 written for one layer and for every layer once (a
                forward pass's decodes), so 1 / pass_s bounds the decode steps per second; DFloat11's decoder and a
                pinned host-to-GPU copy of the same bytes for comparison
  hotswap.tsv   vLLM hot-swap per policy and rate: throughput, latencies, swaps (median and range of the repeats)
"""
import glob, json, os, re, statistics, sys

out, raws = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
tables, meta = {}, []
GCOLS = ["model", "config", "tp", "rate", "completed", "failed", "ttft_p50_ms", "ttft_p99_ms", "tpot_p50_ms",
         "tpot_p99_ms", "output_tok_s", "request_s", "goodput_req_s_by_slo", "kv_cache_tokens", "server_load_s", "error"]


RUN = None                                             # the tag of the job being read; every row ends with it


def row(table, cols, vals):
    cols, vals = cols + ["run"], vals + [RUN]
    t = tables.setdefault(table, [cols, []])
    if t[0] != cols: raise ValueError(f"{table}: columns differ")
    t[1].append(vals)


def fmt(v):
    if v is None: return ""
    if isinstance(v, float): return f"{v:.6g}"
    if isinstance(v, (list, tuple)): return ",".join(fmt(x) for x in v)
    return str(v)


def med(v): return statistics.median(v) if v else None


def one_line(s):
    """an error message fit for one TSV cell: its last non-empty line, tabs and newlines removed"""
    if not s: return ""
    lines = [l.strip() for l in str(s).splitlines() if l.strip()]
    return (lines[-1] if lines else "").replace("\t", " ")


def system(d):
    """plain, df11, cmx<s> (the label's leading part), and the decode-ahead mode"""
    lab = d.get("label", ""); mode = d.get("prefetch") or "none"
    base = re.sub(r"_(fast|compact|load\d+|cold|nv\d*|noverify.*)$", "", lab)
    return base, mode


for rd in raws:
    files = {os.path.basename(p): p for p in glob.glob(os.path.join(rd, "*"))}
    notes = open(files["notes.txt"]).read() if "notes.txt" in files else ""
    start = re.search(r"start (\S+?)(?: \(cmx-oss (\S+?)(?:, job (\S+))?\))?: (.*)", notes)
    tag = start.group(1) if start else os.path.basename(rd.rstrip("/"))
    # job.txt ("- COMMIT"), for jobs whose start note did not name the commit
    jt = open(files["job.txt"]).read().split(None, 1) if "job.txt" in files else ["?", "?"]
    meta.append(f"{tag}: cmx-oss "
                f"{start.group(2) if start and start.group(2) else jt[1].strip()}, {start.group(4).strip() if start else '?'}")
    model = re.match(r"[a-z]+\d*", tag).group(0)
    RUN = tag
    J = {}
    for name, p in files.items():
        if not name.startswith(tag + "_") or name.endswith(".err") or name.endswith(".tsv"): continue
        try: d = json.load(open(p))
        except Exception: continue
        if isinstance(d, dict) and "missing" not in d: J[name[len(tag) + 1:]] = d

    loads = {}
    for lab, d in sorted(J.items()):
        if "throughput" in d and "kv_tokens" not in d and "mode" in d:            # infer_bench with timings
            sysn, mode = system(d)
            ref = J.get("plain", {}).get("logits_sha")
            for t in d["throughput"]:
                status = "oom" if t.get("oom") else ("ok" if "tok_s" in t else "no result")
                row("tok_s", ["model", "system", "decode_ahead", "batch", "tok_s_median", "tok_s_min", "tok_s_max",
                              "reps", "peak_bytes", "archive_bytes", "logits_equal_plain", "status", "label"],
                    [model, sysn, mode, t["batch"], t.get("tok_s"), t.get("tok_s_min"), t.get("tok_s_max"), len(t.get("s_all", [])),
                     t.get("peak_bytes"), d.get("archive_bytes"), (d.get("logits_sha") == ref) if ref and d.get("logits_sha") else None,
                     status, lab])
            row("memory", ["model", "system", "decode_ahead", "weights_gpu_bytes", "buffer_bytes", "kv_capacity_tokens",
                           "peak_bytes_b64", "vllm_kv_tokens", "label"],
                [model, sysn, mode, d.get("weights_gpu_bytes"), d.get("shared_buffer_bytes") or d.get("df11_buffer_bytes"),
                 d.get("kv_capacity_tokens"), next((t.get("peak_bytes") for t in d["throughput"] if t["batch"] == 64), None), None, lab])
        if "load_s" in d and "mode" in d and "kv_tokens" not in d:                  # every infer_bench run loads
            sysn, mode = system(d)                                                   # fast/compact load differently
            cond = "cold" if d.get("cold") else "warm"
            key = (sysn, mode, cond, d.get("verify", None))
            loads.setdefault(key, []).append(d)
        if "kv_tokens" in d and "throughput" in d:                                   # vllm_bench
            sysn = lab.replace("vllm_", "")
            row("memory", ["model", "system", "decode_ahead", "weights_gpu_bytes", "buffer_bytes", "kv_capacity_tokens",
                           "peak_bytes_b64", "vllm_kv_tokens", "label"],
                [model, "vllm_" + sysn, d.get("prefetch") or "none", None, None, None, None, d["kv_tokens"], lab])
            for t in d["throughput"]:
                row("vllm_tok_s", ["model", "system", "tp", "graphs", "batch", "tok_s_median", "reps", "load_s", "greedy_sha", "label"],
                    [model, sysn, d.get("tp", 1), d.get("graphs") or ("eager" if d.get("eager") else "default"), t["batch"],
                     t["tok_s"], len(t.get("s_all", [])), d.get("load_s"), d.get("greedy_sha"), lab])
        if "base_upload_s" in d and "loads" in d:                                     # ref_load_bench (transcode may be missing)
            for v in (True, False):
                L = [x for x in d.get("loads", []) if x["verify"] == v]
                ph = sorted({k for x in L for k in x["phases"]})
                row("ref_load", ["model", "label", "verify", "loads", "load_s_median", "load_s_min", "load_s_max", "phases_median",
                                 "archive_bytes", "ft_bytes", "base_upload_s", "decode_pass_gbps", "transcode_bf16_gbps_median",
                                 "transcode_bf16_gbps_range", "logits_equal"],
                    [model, d["label"], v, len(L), med([x["load_s"] for x in L]), min((x["load_s"] for x in L), default=None),
                     max((x["load_s"] for x in L), default=None),
                     ";".join(f"{k}={med([x['phases'].get(k, 0) for x in L]):.3f}" for k in ph), d.get("archive_bytes"), d.get("ft_bytes"),
                     d.get("base_upload_s"), d.get("decode_pass_gbps"), d.get("transcode_bf16_gbps_median"),
                     d.get("transcode_bf16_gbps_range"), d.get("logits_equal") and all(t.get("logits_equal") for t in d.get("transcode", []))])
        if "rates" in d and "server_cmd" in d:                                        # goodput_bench
            ar = d.get("args", {})
            cfg = lab[2:] if lab.startswith("g_") else lab
            if not d["rates"]:
                row("goodput", GCOLS, [model, cfg, ar.get("tp"), None, None, None, None, None, None, None, None, None, None,
                                       d.get("kv_cache_tokens"), d.get("load_s"), d.get("error") or "no rates"])
            for r in d["rates"]:
                gp = r.get("goodput", {})
                rate = r.get("request_rate", r.get("rate"))                          # failed runs record only "rate"
                row("goodput", GCOLS, [model, cfg, ar.get("tp"), rate, r.get("completed"), r.get("failed"),
                                       r.get("p50_ttft_ms"), r.get("p99_ttft_ms"), r.get("p50_tpot_ms"), r.get("p99_tpot_ms"),
                                       r.get("output_throughput"), r.get("request_throughput"),
                                       ";".join(f"{k}={v:.4g}" for k, v in gp.items() if v is not None), d.get("kv_cache_tokens"),
                                       d.get("load_s"), one_line(r.get("error"))])
        if "sets" in d and "pinned_copy" in d:                                        # decode_sweep: the kernel alone
            DC = ["model", "decoder", "s_kib", "archive_bytes", "archive_pct", "layer_gbps", "pass_bytes", "pass_s",
                  "pass_gbps", "max_steps_per_s", "errors"]
            for r in d["sets"]:
                p_ = r.get("pass", {})
                row("decode", DC, [model, "cmx", r.get("sub_stream_kib"), r.get("archive_bytes"), r.get("pct"),
                                   r.get("layers_1", {}).get("gbps"), p_.get("bytes"), p_.get("s"), p_.get("gbps"),
                                   1 / p_["s"] if p_.get("s") else None, p_.get("errors")])
            df = d.get("df11") or {}
            if df.get("pass_s"):
                row("decode", DC, [model, "df11", None, None, None, df.get("layer_median_gbps"), df.get("pass_bytes"),
                                   df.get("pass_s"), df.get("pass_gbps"), 1 / df["pass_s"], None])
            for c in d["pinned_copy"]:
                row("decode", DC, [model, "pinned_h2d_copy", None, None, None, None, c["bytes"], c["s"], c["gbps"], None, None])
        if "runs" in d and "policy" in d:                                             # vllm_hotswap_bench
            ar = d.get("args", {})
            row("hotswap", ["model", "policy", "rate", "repeats", "tok_s_median", "tok_s_range", "lat_p50_median", "lat_p90_median",
                            "ttft_p50_median", "swaps_median", "swap_s_mean_median", "held_outside_bytes", "transient_bytes",
                            "gpu_memory_utilization", "kv_tokens", "budget_gb", "label"],
                [model, d["policy"], ar.get("rate"), len(d["runs"]), d.get("tok_s_median"), d.get("tok_s_range"), d.get("lat_p50_median"),
                 d.get("lat_p90_median"), d.get("ttft_p50_median"), med([r["swaps"] for r in d["runs"]]), d.get("swap_s_mean_median"),
                 d.get("held_outside_bytes"), d.get("transient_bytes"), d.get("gpu_memory_utilization"), d.get("kv_tokens"),
                 ar.get("budget_gb"), lab])
    for (sysn, mode, cond, verify), L in sorted(loads.items(), key=lambda kv: str(kv[0])):
        ph = sorted({k for d in L for k in d.get("load_phases", {})})
        s = [d["load_s"] for d in L]
        row("load", ["model", "system", "decode_ahead", "condition", "verify", "loads", "load_s_median", "load_s_min",
                     "load_s_max", "phases_median", "archive_bytes", "bf16_bytes"],
            [model, sysn, mode, cond, verify, len(L), med(s), min(s), max(s),
             ";".join(f"{k}={med([d.get('load_phases', {}).get(k, 0) for d in L]):.3f}" for k in ph),
             L[0].get("archive_bytes"), L[0].get("orig_safetensors_bytes")])
    sz = next((p for n, p in files.items() if n.endswith("sizes.tsv") or n == f"{tag}_sizes"), None)
    if sz:
        lines = [l.split("\t") for l in open(sz).read().splitlines() if l.strip()]
        for v in lines[1:]:
            s, lanes, bf, alone, given = (int(x) for x in v[:5])
            dec = J.get(f"ftr_cmx{s}_dec", {})
            row("sizes", ["model", "s_kib", "lanes", "format", "bf16_bytes", "alone_bytes", "alone_pct", "given_base_bytes",
                          "given_base_pct", "decode_tok_s_b1", "decode_gbps"],
                [model, s, lanes, "BFR7" if s == 0 else "BFR8", bf, alone, 100 * alone / bf, given, 100 * given / bf,
                 next((t["tok_s"] for t in dec.get("throughput", []) if t["batch"] == 1), None),
                 J.get(f"ref{s}", {}).get("decode_pass_gbps")])

for name, (cols, rows) in tables.items():
    with open(os.path.join(out, name + ".tsv"), "w") as f:
        f.write("# generated by bench/results_to_tsv.py from the GPU jobs' results\n")
        for m in meta: f.write(f"# {m}\n")
        f.write("\t".join(cols) + "\n")
        for r in rows: f.write("\t".join(fmt(v) for v in r) + "\n")
    print(name, len(rows))
