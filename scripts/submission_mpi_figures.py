"""Render the archived three-trial MPI measurements without running a benchmark."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.make_figures import BLUE, GREEN, GREY, INK, MUTED, _axes, _font, _frame, _nice

AUDIT = ROOT / "docs/final_audit"


def panel(draw, box, title, values, labels, *, ranges=None, unit="", color=BLUE):
    left, top, right, bottom = box
    maximum = max(high for _, high in ranges) if ranges else max(values)
    maximum = max(maximum, 1e-6)
    height, step = _nice(maximum * 1.28, 4)
    _axes(draw, left, top, right, bottom, height, step, 4, "")
    draw.text((left, top - 35), title, font=_font(17, True), fill=INK)
    slot = (right - left) / len(values)
    for index, (value, label) in enumerate(zip(values, labels)):
        center = left + (index + 0.5) * slot
        y = bottom - (bottom - top) * value / height
        draw.rectangle((center - 25, y, center + 25, bottom), fill=color)
        if ranges:
            low, high = ranges[index]
            low_y = bottom - (bottom - top) * low / height
            high_y = bottom - (bottom - top) * high / height
            draw.line((center, low_y, center, high_y), fill=INK, width=2)
            for endpoint in (low_y, high_y):
                draw.line((center - 7, endpoint, center + 7, endpoint), fill=INK, width=2)
            y = high_y
        value_label = f"{value:.2f}{unit}"
        draw.text((center, y - 16), value_label, anchor="ms", font=_font(13, True), fill=INK)
        draw.text((center, bottom + 20), label, anchor="mm", font=_font(14), fill=MUTED)


def render(report):
    rows = report["rows"]
    mpi = rows[1:]
    keys = [f"{row[0]} ranks" if row[0] > 1 else "1 rank" for row in mpi]
    subtitle = f"Microsoft MPI · {report['meta']['candidates']} fixed synthetic candidates · Three trials per run"
    image, draw = _frame("MPI search time and scaling", subtitle)
    spans = []
    for rank in (0, 1, 2, 4):
        trials = [t["wall_s"] * 1000 for t in report["trials"] if t["ranks"] == rank]
        spans.append((min(trials), max(trials)))
    panel(draw, (123, 185, 520, 467), "Wall time (ms), median and range",
          [row[1] * 1000 for row in rows], ["Serial", *keys], ranges=spans)
    panel(draw, (615, 185, 935, 467), "Speedup relative to one MPI rank",
          [row[3] for row in mpi], keys, unit="x", color=GREEN)
    draw.text((60, 553), "MPI wall time includes collection. Serial uses the same corpus and matching rule.",
              font=_font(14), fill=MUTED)
    image.save(AUDIT / "mpi_time_scaling.png")

    image, draw = _frame("MPI parallel costs", subtitle)
    panel(draw, (102, 185, 335, 467), "Efficiency",
          [row[4] for row in mpi], keys, unit="%")
    panel(draw, (408, 185, 638, 467), "Collectives (ms)",
          [row[6] for row in mpi], keys, color=GREEN)
    panel(draw, (707, 185, 938, 467), "Work-time imbalance",
          [row[5] for row in mpi], keys, unit="%", color=GREY)
    draw.text((60, 553), "Collectives include broadcast, scatter and gather. Launch time is reported separately.",
              font=_font(14), fill=MUTED)
    image.save(AUDIT / "mpi_parallel_costs.png")


if __name__ == "__main__":
    render(json.loads((AUDIT / "mpi_search_final.json").read_text(encoding="utf-8")))
