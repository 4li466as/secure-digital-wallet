"""Draw the benchmark figures (PNG) required by the submission.

Reads the newest MPI and CUDA benchmark JSON reports in data/benchmarks/
and writes:

    data/benchmarks/fig_mpi_walltime.png
    data/benchmarks/fig_mpi_speedup_efficiency.png
    data/benchmarks/fig_cuda_cpu_vs_gpu.png

No plotting library is needed: the figures are drawn with Pillow, which the
project already depends on.

Usage:
    python scripts/make_figures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "benchmarks"

W, H = 1000, 600
BG = (255, 255, 255)
INK = (24, 32, 44)
MUTED = (96, 108, 124)
GRID = (226, 232, 240)
AXIS = (140, 152, 168)

BLUE = (37, 99, 235)
ORANGE = (234, 120, 32)
GREEN = (22, 150, 92)
GREY = (150, 160, 172)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = ["arialbd.ttf", "segoeuib.ttf"] if bold else ["arial.ttf", "segoeui.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _latest(pattern: str) -> dict:
    files = sorted(BENCH.glob(pattern))
    if not files:
        raise SystemExit(f"No benchmark report matching {pattern} in {BENCH}")
    return json.loads(files[-1].read_text(encoding="utf-8"))


def _frame(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((60, 34), title, font=_font(26, True), fill=INK)
    d.text((60, 72), subtitle, font=_font(15), fill=MUTED)
    d.line([(60, 104), (W - 60, 104)], fill=GRID, width=2)
    return img, d


def _note(d: ImageDraw.ImageDraw, text: str) -> None:
    d.text((60, H - 46), text, font=_font(13), fill=MUTED)


def _nice(peak: float, ticks: int = 4) -> tuple[float, float]:
    """Return (top value, step) on a 1/2/2.5/5 x 10^k ladder."""
    raw = max(peak, 1e-9) / ticks
    exp = math.floor(math.log10(raw))
    base = raw / (10 ** exp)
    step = next(m for m in (1.0, 2.0, 2.5, 5.0, 10.0) if base <= m) * (10 ** exp)
    top = step * ticks
    while top < peak:
        top += step
    return top, step


def _fmt(value: float, step: float) -> str:
    if step >= 10:
        return f"{value:.0f}"
    if step >= 1:
        return f"{value:g}"
    decimals = max(1, -int(math.floor(math.log10(step))))
    return f"{value:.{decimals}f}"


def _axes(d, left, top, right, bottom, top_val, step, ticks, ylabel):
    for i in range(ticks + 1):
        y = bottom - (bottom - top) * i / ticks
        d.line([(left, y), (right, y)], fill=GRID, width=1)
        label = _fmt(step * i, step)
        d.text((left - 12 - d.textlength(label, font=_font(13)), y - 8), label,
               font=_font(13), fill=MUTED)
    d.line([(left, top), (left, bottom)], fill=AXIS, width=2)
    d.line([(left, bottom), (right, bottom)], fill=AXIS, width=2)
    d.text((left - 56, top - 28), ylabel, font=_font(13), fill=MUTED)


def _legend(d, x, y, items):
    for name, colour in items:
        d.rectangle([x, y + 3, x + 14, y + 15], fill=colour)
        d.text((x + 22, y), name, font=_font(13), fill=INK)
        x += 34 + d.textlength(name, font=_font(13))


def mpi_figures() -> tuple[str, list[str]]:
    rep = _latest("mpi_search_*.json")
    rows = rep["rows"]
    ranks = [str(r[0]) for r in rows]
    med = [float(r[1]) for r in rows]
    lo = [float(r[2]) for r in rows]
    hi = [float(r[3]) for r in rows]
    speed = [float(r[4]) for r in rows]
    eff = [float(r[5]) for r in rows]
    transport = rep["meta"].get("transport", "unknown")

    # --- Figure 1: median wall clock with min/max whiskers -------------------
    img, d = _frame(
        "MPI search: median wall-clock time",
        f"{rep['meta']['corpus candidates']} candidates, "
        f"{rep['meta']['trials per configuration']} trials, transport = {transport}",
    )
    left, top, right, bottom = 130, 150, W - 80, H - 110
    top_val, step = _nice(max(hi) * 1.1, 4)
    _axes(d, left, top, right, bottom, top_val, step, 4, "seconds")
    slot = (right - left) / len(ranks)
    bw = min(90.0, slot * 0.45)
    for i, r in enumerate(ranks):
        cx = left + slot * (i + 0.5)
        ymed = bottom - (bottom - top) * (med[i] / top_val)
        ylo = bottom - (bottom - top) * (lo[i] / top_val)
        yhi = bottom - (bottom - top) * (hi[i] / top_val)
        d.rectangle([cx - bw / 2, ymed, cx + bw / 2, bottom], fill=BLUE)
        d.line([(cx, ylo), (cx, yhi)], fill=INK, width=2)
        d.line([(cx - 10, yhi), (cx + 10, yhi)], fill=INK, width=2)
        d.line([(cx - 10, ylo), (cx + 10, ylo)], fill=INK, width=2)
        label = f"{med[i]:.3f}"
        d.text((cx - d.textlength(label, font=_font(14, True)) / 2, yhi - 26),
               label, font=_font(14, True), fill=INK)
        name = f"{r} rank" + ("" if r == "1" else "s")
        d.text((cx - d.textlength(name, font=_font(15)) / 2, bottom + 12), name,
               font=_font(15), fill=INK)
    _legend(d, left, top - 44, [("median", BLUE), ("min-max range", INK)])
    _note(d, "Bars: median of the trials. Whiskers: min to max. Includes partition, rank start and result collection.")
    img.save(BENCH / "fig_mpi_walltime.png")

    # --- Figure 2: speedup and efficiency ------------------------------------
    img, d = _frame(
        "MPI search: speedup and parallel efficiency",
        f"measured on {transport}; the grey line is ideal speedup",
    )
    panels = [
        (60, 470, "speedup S = T1 / Tp", speed, "{:.2f}", max(max(speed), max(int(r) for r in ranks)), True),
        (530, W - 60, "efficiency E = S / p (%)", eff, "{:.1f}", max(eff), False),
    ]
    for (pl, pr, ylab, vals, fmt, peak_hint, with_ideal) in panels:
        top, bottom = 168, H - 120
        inner_l, inner_r = pl + 62, pr
        top_val, step = _nice(peak_hint * 1.05, 4)
        _axes(d, inner_l, top, inner_r, bottom, top_val, step, 4, ylab)
        slot = (inner_r - inner_l) / len(ranks)
        bw = min(56.0, slot * 0.4)
        for i, r in enumerate(ranks):
            cx = inner_l + slot * (i + 0.5)
            y = bottom - (bottom - top) * (vals[i] / top_val)
            d.rectangle([cx - bw / 2, y, cx + bw / 2, bottom], fill=BLUE)
            label = fmt.format(vals[i])
            d.text((cx - d.textlength(label, font=_font(13, True)) / 2, y - 22),
                   label, font=_font(13, True), fill=INK)
            d.text((cx - d.textlength(r, font=_font(14)) / 2, bottom + 12), r,
                   font=_font(14), fill=INK)
        if with_ideal:
            pts = [(inner_l + slot * (i + 0.5),
                    bottom - (bottom - top) * (min(int(r), top_val) / top_val))
                   for i, r in enumerate(ranks)]
            for a, b in zip(pts, pts[1:]):
                d.line([a, b], fill=GREY, width=2)
            for cx, cy in pts:
                d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], outline=GREY, width=2)
            _legend(d, inner_r - 235, top - 42, [("measured", BLUE), ("ideal (S = p)", GREY)])
        else:
            _legend(d, inner_r - 100, top - 42, [("measured", BLUE)])
    _note(d, f"Real MPI run ({transport}). Efficiency drops where rank start-up and the serial gather "
             "become a visible share of a short run.")
    img.save(BENCH / "fig_mpi_speedup_efficiency.png")

    return rep["generated_at"], [f"{r[0]} ranks: median {r[1]} s, S={r[4]}, E={r[5]}%" for r in rows]


def cuda_figure() -> dict:
    rep = _latest("cuda_detect_*.json")
    rows = rep["rows"]
    cols = rep["columns"]
    i_pre = cols.index("preprocess median (ms)")
    i_inf = cols.index("inference median (ms)")
    i_tot = cols.index("total median (ms)")
    i_spd = cols.index("speedup vs CPU")

    bars = []
    for row in rows:
        pre = float(row[i_pre])
        inf = float(row[i_inf])
        tot = float(row[i_tot])
        bars.append({"label": row[0].split(" (")[0],
                     "pre": pre, "inf": inf,
                     "other": max(0.0, tot - pre - inf),
                     "tot": tot, "speedup": row[i_spd]})
    gpu_row = bars[1] if len(bars) > 1 else None

    img, d = _frame(
        ("CUDA deepfake detection: CPU path vs GPU path" if gpu_row
         else "CUDA deepfake detection: CPU path timing"),
        f"{rep['meta']['images per batch']} images per batch, "
        f"{rep['meta']['trials']} trials, device = {rep['meta'].get('device')}",
    )
    left, top, right, bottom = 130, 160, W - 80, H - 140
    top_val, step = _nice(max(b["tot"] for b in bars) * 1.15, 4)
    _axes(d, left, top, right, bottom, top_val, step, 4, "milliseconds")

    slot = (right - left) / len(bars)
    bw = min(170.0, slot * 0.42)
    for i, bar in enumerate(bars):
        cx = left + slot * (i + 0.5)
        acc = 0.0
        segs = []
        for name, val, colour in (("preprocessing", bar["pre"], BLUE),
                                  ("inference", bar["inf"], GREEN),
                                  ("decode + other", bar["other"], ORANGE)):
            y0 = bottom - (bottom - top) * (acc / top_val)
            y1 = bottom - (bottom - top) * ((acc + val) / top_val)
            d.rectangle([cx - bw / 2, y1, cx + bw / 2, y0], fill=colour)
            if val > 6:
                segs.append(((y0 + y1) / 2, f"{name} {val:.1f} ms"))
            acc += val
        # Stack the segment labels with a minimum gap so thin slices stay readable,
        # and pull the stack back inside the plot if it runs past the baseline.
        segs.sort(key=lambda s: s[0])
        ys = []
        for _, _ in segs:
            y = segs[len(ys)][0]
            if ys and y - ys[-1] < 20:
                y = ys[-1] + 20
            ys.append(y)
        if ys and ys[-1] > bottom:
            shift = ys[-1] - bottom
            ys = [y - shift for y in ys]
        for (yc, text), y in zip(segs, ys):
            d.line([(cx + bw / 2 + 3, yc), (cx + bw / 2 + 10, y + 8)], fill=AXIS, width=1)
            d.text((cx + bw / 2 + 14, y), text, font=_font(12), fill=INK)
        d.text((cx - d.textlength(bar["label"], font=_font(15, True)) / 2, bottom + 14),
               bar["label"], font=_font(15, True), fill=INK)
        total_label = f"total {bar['tot']:.1f} ms"
        d.text((cx - d.textlength(total_label, font=_font(14, True)) / 2,
                bottom - (bottom - top) * (bar["tot"] / top_val) - 26),
               total_label, font=_font(14, True), fill=INK)

    _legend(d, right - 470, top - 42, [("preprocessing kernel", BLUE),
                                       ("inference", GREEN),
                                       ("decode + other", ORANGE)])
    if gpu_row:
        note = (f"Real GPU run on {rep['meta'].get('device')}: preprocessing "
                f"{bars[0]['pre'] / gpu_row['pre']:.1f}x faster on the GPU, but transfers and the "
                f"host-side classifier leave the end-to-end batch {gpu_row['speedup']}x.")
    else:
        note = ("GPU row is empty: no NVIDIA device on this host and nothing is estimated. "
                "Run scripts/bench_cuda.py on a CUDA host to fill it.")
    _note(d, note)
    img.save(BENCH / "fig_cuda_cpu_vs_gpu.png")
    return {"total": bars[0]["tot"], "pre": bars[0]["pre"], "inf": bars[0]["inf"],
            "gpu": rep["meta"].get("cuda available")}


def main() -> None:
    BENCH.mkdir(parents=True, exist_ok=True)
    stamp, mpi_lines = mpi_figures()
    cuda = cuda_figure()
    print(f"MPI report: {stamp}")
    for line in mpi_lines:
        print("  " + line)
    print(f"CUDA CPU totals: preprocess {cuda['pre']} ms, inference {cuda['inf']} ms, "
          f"total {cuda['total']} ms, GPU available: {cuda['gpu']}")
    for name in ("fig_mpi_walltime.png", "fig_mpi_speedup_efficiency.png", "fig_cuda_cpu_vs_gpu.png"):
        print(f"wrote data/benchmarks/{name}")


if __name__ == "__main__":
    main()
