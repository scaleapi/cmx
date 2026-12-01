#!/usr/bin/env python3
"""Two square README/social charts for cmx, written as SVG (stdlib only).
Usage: python3 docs/make_charts.py OUTDIR   ->  OUTDIR/{pareto,gpu}{,-dark}.svg (PNGs: rsvg-convert -w 1080)
Data: the benchmark runs of the Per-File Models paper (released codec, format v4);
GPU points from the bf16ref GPU results (Qwen3-14B, one H100)."""
import math, sys, os

W = H = 1080
FONT = "'Helvetica Neue', Helvetica, Arial, sans-serif"
THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
                  grid="#e1e0d9", axis="#c3c2b7", accent="#2a78d6"),
    "dark":  dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#898781",
                  grid="#2c2c2a", axis="#383835", accent="#3987e5"),
}
# plot box
L, R, T, B = 130, 1020, 205, 900

def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

class Plot:
    def __init__(self, xlo, xhi, ylo, yhi, xlog, ylog):
        self.xlo, self.xhi, self.ylo, self.yhi, self.xlog, self.ylog = xlo, xhi, ylo, yhi, xlog, ylog
    def _n(self, v, lo, hi, log):
        if log: return (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        return (v - lo) / (hi - lo)
    def x(self, v): return L + self._n(v, self.xlo, self.xhi, self.xlog) * (R - L)
    def y(self, v): return B - self._n(v, self.ylo, self.yhi, self.ylog) * (B - T)

def text(x, y, s, size, fill, weight=400, anchor="start", extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" {extra}>{esc(s)}</text>')

def frame(c, title, subtitle, foot1, foot2):
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         f'<rect width="{W}" height="{H}" fill="{c["surface"]}"/>',
         text(60, 92, title, 46, c["ink"], 700),
         text(60, 140, subtitle, 25, c["ink2"]),
         text(60, 1010, foot1, 22, c["ink2"]),
         text(60, 1044, foot2, 20, c["muted"])]
    return o

def axes(o, c, p, xt, yt, xlabel, ylabel, xfmt, yfmt):
    for v in yt:
        y = p.y(v)
        o.append(f'<line x1="{L}" y1="{y:.1f}" x2="{R}" y2="{y:.1f}" stroke="{c["grid"]}" stroke-width="1"/>')
        o.append(text(L - 14, y + 8, yfmt(v), 22, c["muted"], anchor="end"))
    for v in xt:
        x = p.x(v)
        o.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{B}" stroke="{c["grid"]}" stroke-width="1"/>')
        o.append(text(x, B + 34, xfmt(v), 22, c["muted"], anchor="middle"))
    o.append(f'<line x1="{L}" y1="{B}" x2="{R}" y2="{B}" stroke="{c["axis"]}" stroke-width="2"/>')
    o.append(text((L + R) / 2, B + 74, xlabel, 24, c["ink2"], anchor="middle"))
    o.append(text(L - 92, (T + B) / 2, ylabel, 24, c["ink2"], anchor="middle",
                  extra=f'transform="rotate(-90 {L - 92} {(T + B) / 2})"'))

def dot(x, y, r, fill, ring):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{ring}" stroke-width="2"/>'

# ---------------------------------------------------------------- left: Pareto across benchmarks
# Geometric mean over the 7 benchmarks on which paq8px was also run (Calgary, Canterbury, Canterbury large,
# Silesia, AIT, enwik8, Kodak); every codec at its strongest setting, one thread. Size: compressed size
# relative to gzip -9 on each benchmark. Speed: compression throughput (input MB / compression s).
GEN = [("gzip", 100.00, 12.4881), ("bzip2", 81.03, 16.2298), ("zstd -22", 80.33, 5.2677),
       ("xz -9e", 77.46, 4.1015), ("brotli -11", 77.81, 1.0068), ("bsc", 70.85, 23.4270),
       ("zpaq -m5", 63.06, 0.6815), ("paq8px -11", 50.07, 0.0174)]
CMXG = [("cmx", 58.91, 0.2188), ("cmx --max", 58.81, 0.1928)]
# label placement: (dx, dy, anchor)
GEN_LAB = {"gzip": (18, 8, "start"), "bzip2": (0, -22, "middle"), "zstd -22": (-6, -22, "middle"),
           "xz -9e": (6, 40, "middle"), "brotli -11": (0, -22, "middle"), "bsc": (0, 40, "middle"),
           "zpaq -m5": (0, -50, "middle"), "paq8px -11": (-20, -26, "start")}

def hms(sec):
    if sec < 60: return f"{sec:.0f} s"
    if sec < 3600: return f"{sec/60:.0f} min"
    return f"{sec/3600:.1f} h" if sec < 36000 else f"{sec/3600:.0f} h"

def pareto(theme):
    c = THEMES[theme]
    sec = lambda mbs: 1000.0 / mbs                      # seconds to compress 1 GB
    p = Plot(20, 200000, 36, 105, True, False)
    o = frame(c, "General data: Pareto-optimal",
              "Average of 7 benchmarks (text, binaries, images), one thread",
              "paq8px is 15% smaller but 13× slower; zpaq is 3× faster but 7% larger.",
              "Geometric mean, strongest setting of each codec. Lower left is better.  github.com/scaleapi/cmx")
    axes(o, c, p, [60, 600, 3600, 36000], [40, 50, 60, 70, 80, 90, 100],
         "time to compress 1 GB (log scale)", "compressed size, % of gzip -9",
         lambda v: {60: "1 min", 600: "10 min", 3600: "1 hour", 36000: "10 hours"}[v], lambda v: f"{v:.0f}%")
    front, best = [], 1e9
    for t, sz in sorted([(sec(sp), sz) for _, sz, sp in GEN + CMXG]):
        if sz < best: front.append((t, sz)); best = sz
    pl = " ".join(f"{p.x(t):.1f},{p.y(sz):.1f}" for t, sz in front)
    o.append(f'<polyline points="{pl}" fill="none" stroke="{c["ink2"]}" stroke-width="2" stroke-dasharray="8 7"/>')
    for name, sz, sp in GEN:
        x, y = p.x(sec(sp)), p.y(sz)
        o.append(dot(x, y, 9, c["muted"], c["surface"]))
        dx, dy, an = GEN_LAB[name]
        o.append(text(x + dx, y + dy, name, 24, c["ink2"], anchor=an))
    for name, sz, sp in CMXG:
        o.append(dot(p.x(sec(sp)), p.y(sz), 14, c["accent"], c["surface"]))
    cx, cy = p.x(sec(CMXG[0][2])), p.y(CMXG[0][1])
    o.append(text(cx, cy - 34, "cmx", 34, c["ink"], 700, anchor="middle"))
    # the gap to paq8px, drawn as a bracket under both points
    px_, py_ = p.x(sec(GEN[7][2])), p.y(GEN[7][1])
    yb = p.y(41.5)
    o.append(f'<path d="M{cx:.1f},{yb-14:.1f} V{yb:.1f} H{px_:.1f} V{yb-14:.1f}" fill="none" stroke="{c["ink2"]}" stroke-width="2"/>')
    o.append(text((cx + px_) / 2, yb + 36, "cmx is 13× faster", 28, c["ink"], 700, anchor="middle"))
    o.append(text(cx, cy + 50, f"{hms(sec(CMXG[0][2]))} per GB", 22, c["ink2"], anchor="middle"))
    o.append(text(px_, py_ + 40, f"{hms(sec(GEN[7][2]))} per GB", 22, c["ink2"], anchor="middle"))
    zx, zy = p.x(sec(GEN[6][2])), p.y(GEN[6][1])
    o.append(text(zx, zy - 22, f"{hms(sec(GEN[6][2]))} per GB", 22, c["ink2"], anchor="middle"))
    o.append(text(L + 8, p.y(103), "dashed: Pareto frontier", 21, c["muted"]))
    o.append("</svg>")
    return "\n".join(o)

# ---------------------------------------------------------------- right: GPU
def gpu(theme):
    # Qwen3-14B, one H100, decode from GPU memory (bf16ref GPU results: gpu/v2 and gpu/v3).
    # Default layout: 256 KiB sub-streams; -s 64: 64 KiB sub-streams (faster decode, +0.11 pp size).
    c = THEMES[theme]
    p = Plot(38, 72, 1, 2000, False, True)
    o = frame(c, "GPU: DFloat11's speed or faster, smaller",
              "Qwen3-14B (29.5 GB), one H100, decoding from GPU memory",
              "With -s 64, cmx decodes 1.08× faster than DFloat11, with an archive 1.9 points smaller;",
              "at the default layout, 0.98× its speed. Upper left is better.  github.com/scaleapi/cmx")
    axes(o, c, p, [40, 45, 50, 55, 60, 65, 70], [1, 10, 100, 1000],
         "archive size, % of the original bfloat16 weights", "decode speed (GB/s, log scale)",
         lambda v: f"{v:.0f}%", lambda v: f"{v:,.0f}")
    # DFloat11 (its own kernel, published archive) and ZipNN (CPU only)
    x, y = p.x(68.17), p.y(529)
    o.append(dot(x, y, 9, c["muted"], c["surface"]))
    o.append(text(x - 34, y + 50, "DFloat11", 26, c["ink"], 700))
    o.append(text(x - 34, y + 80, "529 GB/s · 68.17%", 22, c["ink2"]))
    x, y = p.x(66.75), p.y(4.0)
    o.append(dot(x, y, 9, c["muted"], c["surface"]))
    o.append(text(x - 20, y - 8, "ZipNN, 192 CPU cores", 26, c["ink"], 700, anchor="end"))
    o.append(text(x - 20, y + 22, "4.0 GB/s · 66.75%", 22, c["ink2"], anchor="end"))
    # cmx
    pts = [(66.27, 571, "cmx --gpu -s 64", "571 GB/s · 66.27%", -24, -40, "end"),
           (66.15, 517, "cmx --gpu (default)", "517 GB/s · 66.15%", -24, 50, "end"),
           (43.84, 275, "cmx --gpu -s 64, given its base", "275 GB/s · 43.84%", -10, 64, "start")]
    for sz, g, name, val, dx, dy, an in pts:
        x, y = p.x(sz), p.y(g)
        o.append(dot(x, y, 13, c["accent"], c["surface"]))
        o.append(text(x + dx, y + dy, name, 26, c["ink"], 700, anchor=an))
        o.append(text(x + dx, y + dy + 30, val, 22, c["ink2"], anchor=an))
    o.append("</svg>")
    return "\n".join(o)

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for th in THEMES:
        sfx = "" if th == "light" else "-dark"
        open(os.path.join(out, f"pareto{sfx}.svg"), "w").write(pareto(th))
        open(os.path.join(out, f"gpu{sfx}.svg"), "w").write(gpu(th))
