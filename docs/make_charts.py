#!/usr/bin/env python3
"""Two square README/social charts for cmx, written as SVG (stdlib only).
Usage: python3 docs/make_charts.py OUTDIR   ->  OUTDIR/{pareto,gpu}{,-dark}.svg (PNGs: rsvg-convert -w 1080)
Data: the AIT Pareto points of the Per-File Models paper (its Pareto figure);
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

# ---------------------------------------------------------------- left: AIT Pareto
AIT = {  # (seconds, bits per byte, setting)
    "zstd":   [(0.33,5.3307),(0.37,5.2484),(0.48,5.2074),(0.57,5.1875),(0.78,5.1763),(1.54,5.1659),(3.28,5.0761),(3.47,5.0759)],
    "brotli": [(0.43,5.3288),(0.51,5.2564),(0.70,5.1562),(0.91,5.1374),(1.28,5.1334),(31.80,4.8693)],
    "xz":     [(3.07,5.1195),(3.65,5.0824),(5.31,4.9404),(5.58,4.9404),(5.75,4.9389)],
    "bsc":    [(2.06,4.8834),(2.47,4.8395),(3.99,4.8117)],
    "zpaq":   [(3.15,5.8527),(4.98,5.6800),(11.01,4.8876),(24.72,4.7634),(118.37,4.6028)],
    "paq8px": [(6173.60,4.4356),(6778.30,4.3589),(7154.10,4.1304)],
}
CMX = [(392.73,4.5401),(528.64,4.5397)]          # cmx, cmx --max
FRONT = [(0.33,5.3307),(0.37,5.2484),(0.48,5.2074),(0.57,5.1875),(0.70,5.1562),(0.91,5.1374),(1.28,5.1334),
         (2.06,4.8834),(2.47,4.8395),(3.99,4.8117),(24.72,4.7634),(118.37,4.6028),(392.73,4.5401),
         (528.64,4.5397),(6173.60,4.4356),(6778.30,4.3589),(7154.10,4.1304)]
# label anchor per family: (point index, dx, dy, anchor)
AIT_LAB = {"zstd": (5, 0, -20, "middle"), "brotli": (5, 0, -22, "middle"), "xz": (4, 14, -6, "start"),
           "bsc": (0, -14, 8, "end"), "zpaq": (0, 16, 8, "start"), "paq8px": (2, -18, 8, "end")}

def pareto(theme):
    c = THEMES[theme]
    p = Plot(0.2, 12000, 4.0, 6.0, True, False)
    o = frame(c, "General data: Pareto-optimal",
              "AIT corpus (38.3 MB), one thread, 32 settings of 7 codecs",
              "cmx is on the size–time frontier in every timing round: no codec is both smaller and faster.",
              "Lower left is better.  github.com/scaleapi/cmx")
    axes(o, c, p, [1, 10, 100, 1000, 10000], [4.0, 4.5, 5.0, 5.5, 6.0],
         "total time, compress + decompress (s, log scale)", "bits per byte",
         lambda v: f"{v:,.0f}", lambda v: f"{v:.1f}")
    pts = " ".join(f"{p.x(t):.1f},{p.y(b):.1f}" for t, b in FRONT)
    o.append(f'<polyline points="{pts}" fill="none" stroke="{c["ink2"]}" stroke-width="2" stroke-dasharray="8 7"/>')
    for name, ser in AIT.items():
        pts = " ".join(f"{p.x(t):.1f},{p.y(b):.1f}" for t, b in ser)
        o.append(f'<polyline points="{pts}" fill="none" stroke="{c["muted"]}" stroke-width="2" stroke-opacity="0.55"/>')
        for t, b in ser:
            o.append(dot(p.x(t), p.y(b), 6, c["muted"], c["surface"]))
        i, dx, dy, a = AIT_LAB[name]
        t, b = ser[i]
        o.append(text(p.x(t) + dx, p.y(b) + dy, name, 24, c["ink2"], anchor=a))
    for t, b in CMX:
        o.append(dot(p.x(t), p.y(b), 13, c["accent"], c["surface"]))
    o.append(text(p.x(CMX[0][0]) - 4, p.y(CMX[0][1]) - 34, "cmx", 34, c["ink"], 700, anchor="middle"))
    o.append(text(p.x(CMX[0][0]) - 4, p.y(CMX[0][1]) + 52, "4.54 bits/byte", 22, c["ink2"], anchor="middle"))
    o.append(text(R - 4, p.y(5.92), "dashed: Pareto frontier", 21, c["muted"], anchor="end"))
    o.append("</svg>")
    return "\n".join(o)

# ---------------------------------------------------------------- right: GPU
def gpu(theme):
    c = THEMES[theme]
    p = Plot(38, 72, 1, 2000, False, True)
    o = frame(c, "GPU: faster than DFloat11, and smaller",
              "Qwen3-14B (29.5 GB), one H100, decoding from GPU memory",
              "cmx decodes 1.08× faster than DFloat11 with an archive 1.9 points smaller;",
              "DFloat11 has no given-the-base mode.  Upper left is better.  github.com/scaleapi/cmx")
    axes(o, c, p, [40, 45, 50, 55, 60, 65, 70], [1, 10, 100, 1000],
         "archive size, % of the original bfloat16 weights", "decode speed (GB/s, log scale)",
         lambda v: f"{v:.0f}%", lambda v: f"{v:,.0f}")
    others = [(68.17, 529, "DFloat11", "529 GB/s · 68.17%", 18, "start"),
              (66.75, 4.0, "ZipNN, 192 CPU cores", "4.0 GB/s · 66.75%", -20, "end")]
    for s, g, name, val, dx, a in others:
        x, y = p.x(s), p.y(g)
        o.append(dot(x, y, 9, c["muted"], c["surface"]))
        xx = x + dx if a == "start" else x + dx
        if name == "DFloat11":
            o.append(text(x - 30, y + 44, name, 26, c["ink"], 700, anchor="middle"))
            o.append(text(x - 30, y + 74, val, 22, c["ink2"], anchor="middle"))
        else:
            o.append(text(xx, y - 8, name, 26, c["ink"], 700, anchor=a))
            o.append(text(xx, y + 22, val, 22, c["ink2"], anchor=a))
    mine = [(66.27, 571, "cmx --gpu", "571 GB/s · 66.27%", "middle", 0, -64),
            (43.84, 275, "cmx --gpu, given its base", "275 GB/s · 43.84%", "start", 24, 8)]
    for s, g, name, val, a, dx, dy in mine:
        x, y = p.x(s), p.y(g)
        o.append(dot(x, y, 14, c["accent"], c["surface"]))
        o.append(text(x + dx, y + dy, name, 28, c["ink"], 700, anchor=a))
        o.append(text(x + dx, y + dy + 32, val, 22, c["ink2"], anchor=a))
    o.append("</svg>")
    return "\n".join(o)

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for th in THEMES:
        sfx = "" if th == "light" else "-dark"
        open(os.path.join(out, f"pareto{sfx}.svg"), "w").write(pareto(th))
        open(os.path.join(out, f"gpu{sfx}.svg"), "w").write(gpu(th))
