"""Render the worked example for the README and the technical report."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, LINE = "#142d47", "#526577", "#d6e0e8"
TEAL, ORANGE = "#007c80", "#bb5119"
BG = "#f8fafb"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "svg.hashsalt": "globeeyes-hmm", "font.size": 12})


def draw(rows):
    fig = plt.figure(figsize=(11.5, 4.72), facecolor=BG)
    ax = fig.add_axes([.109, .286, .862, .535], facecolor=BG)
    ax.set(xlim=(.5, 24.5), ylim=(0, 1))
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_yticks([0, .25, .50, .75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="both", length=0, colors=MUTED, pad=8, labelsize=11)
    ax.set_xticks([])
    ax.grid(axis="y", color=LINE, lw=.8)
    ax.axvspan(9.5, 10.5, color="#e2eaf2", zorder=0)
    fig.text(.033, .907, "Probability of state 1", color=INK, weight="bold", fontsize=16)
    x = [int(r["time"]) for r in rows]
    for key, colour, marker, label, offset in [
        ("filter", TEAL, "o", "Filtered  ·  up to each step", (11, -14)),
        ("smooth", ORANGE, "s", "Smoothed  ·  all 24 steps", (-9, 13)),
    ]:
        p = [float(r[key]) for r in rows]
        ax.plot(x, p, marker=marker, color=colour, lw=2.2, ms=5.6, mec=BG, mew=.75,
                label=label, zorder=3 if key == "filter" else 2)
        ax.plot(10, p[9], marker=marker, color=colour, ms=9, mec="white", mew=1.2, zorder=4)
        ax.annotate(f"{p[9]:.1%}", xy=(10, p[9]), xytext=offset, textcoords="offset points",
                    ha="left" if offset[0] > 0 else "right", color=colour, weight="bold",
                    fontsize=13, zorder=5)
    ax.legend(loc="center right", bbox_to_anchor=(1.013, 1.196), ncol=2, frameon=False,
              handlelength=1.74, columnspacing=1.4, labelcolor=INK, fontsize=11.8)
    for j, (key, label) in enumerate([("time", "Step"), ("symbol", "Symbol"), ("viterbi", "Viterbi")]):
        y = -.138 - .14*j
        ax.text(-.014, y, label, transform=ax.transAxes, ha="right", va="center",
                fontsize=11, weight="bold", color=INK)
        for i, r in zip(x, rows):
            fg, bg = (INK if i == 10 else MUTED), ("#e2eaf2" if i == 10 else BG)
            if key == "viterbi":
                fg, bg = ("white", INK) if r[key] == "1" else (MUTED, "#e1e8ee")
            ax.add_patch(Rectangle((i-.494, y-.062), .988, .124, color=bg, lw=0,
                                   transform=ax.get_xaxis_transform(), clip_on=False))
            ax.text(i, y, r[key], color=fg, transform=ax.get_xaxis_transform(),
                    ha="center", va="center", weight="bold" if i == 10 else "normal", fontsize=11)
    return fig


if __name__ == "__main__":
    with (ROOT / "results/trace.csv").open(encoding="ascii", newline="") as src:
        fig = draw([r for r in csv.DictReader(src) if r["prefix"] == "24"])
    for directory, fmt, meta in [("docs", "svg", {"Date": None}),
                                 ("report", "pdf", {"CreationDate": None})]:
        dest = ROOT / directory / "figures" / f"inference.{fmt}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, metadata=meta)
        if fmt == "svg":
            lines = dest.read_text(encoding="utf-8").splitlines()
            dest.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
