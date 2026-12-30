"""Figure: one stage D window (D232) of span L = 20 min, real horizontal tracks against time.

Input: `training_window_span.json` (same folder), one real train window at KSTL picked on the workstation on 2026-10-31 by the
D232 rule (`traffic_windows.multi.aligned`, the start's take-over refusals not asked) as the first window of 6 commanded
aircraft with 1 taken over, in a permutation of seed 1337. In each lane the curve is the aircraft's horizontal distance
from the airport reference point, 25 km at the top of the lane to 0 at the bottom.

    conda run -n aviation python docs/paper_materials/architecture/training_window_span.py
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
COMMANDED, OBSERVED, RECORDED = "#2f5d8a", "#a9c1da", "#c9ccd1"
INK, MUTED, GUIDE, BAND = "#2b2b2b", "#555555", "#9aa3ad", "#f1f4f8"
LABELS = {"taken_over": "Taken over", "anchor": "Anchor", "joined": "Joined", "recorded": "Recorded"}
ORDER = {"taken_over": 0, "anchor": 1, "joined": 2, "recorded": 3}
RING_KM, LANE, GAP = 25.0, 1.0, 0.55
X_MIN, X_MAX = -330.0, 1930.0

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.cal": "cmsy10", "mathtext.fallback": "stixsans"})

data = json.loads((HERE / "training_window_span.json").read_text())
t0, end, span = data["t0_s"], data["window_end_s"], data["span_s"]
aircraft = [a for a in data["aircraft"] if a["end_s"] >= t0]                     # in the air during the window
aircraft.sort(key=lambda a: (ORDER[a["role"]], a["row0_s"]))

fig, ax = plt.subplots(figsize=(6.6, 2.4))
top = len(aircraft) * (LANE + GAP)
ax.fill_between([0.0, span], 0.0, top, color=BAND, lw=0, zorder=0)
for x, style in ((0.0, (0, (3, 3))), (span, (0, (3, 3))), (end, (0, (3, 3))), (t0, (0, (1, 2.5)))):
    ax.plot([x, x], [0.0, top + (0.5 if x == t0 else 0.0)], color=GUIDE, lw=0.6, ls=style, zorder=1)
ax.text(t0 + 15, top + 0.55, "$t_0$", ha="left", va="bottom", color=INK)


def piece(t, y, lo, hi, color):
    xs = [ti for ti in t if lo <= ti <= hi]
    ys = [yi for ti, yi in zip(t, y) if lo <= ti <= hi]
    ax.plot(xs, ys, color=color, lw=2.0, solid_capstyle="round", solid_joinstyle="round", zorder=3)


for k, a in enumerate(aircraft):
    base = top - (k + 1) * (LANE + GAP) + GAP / 2
    t = [max(X_MIN, min(X_MAX, ti)) for ti in a["t_s"]]
    y = [base + LANE * min(math.hypot(e, n) / 1000.0, RING_KM) / RING_KM for e, n in zip(a["e_m"], a["n_m"])]
    role = a["role"]
    if role == "recorded":
        piece(t, y, X_MIN, X_MAX, RECORDED)
    elif role == "taken_over":
        piece(t, y, X_MIN, t0, RECORDED)
        piece(t, y, t0, X_MAX, COMMANDED)
    else:
        piece(t, y, X_MIN, a["first_step_s"], OBSERVED)
        piece(t, y, a["first_step_s"], X_MAX, COMMANDED)
    if role != "recorded":
        ax.plot([t[-1]], [y[-1]], "o", ms=4.2, mfc="white", mec=COMMANDED, mew=1.2, zorder=4)
    ax.text(X_MIN - 40, base + LANE / 2, LABELS[role], ha="right", va="center", color=MUTED)

ax.set_xlim(X_MIN - 10, X_MAX + 30)
ax.set_ylim(-0.25, top + 1.4)
for side in ("left", "right", "top"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(INK)
ax.spines["bottom"].set_linewidth(0.6)
ax.set_yticks([])
ax.set_xticks([0.0, span, end], ["0", r"$T_{\mathrm{w}}$", "end"])
ax.tick_params(axis="x", length=3, width=0.6, color=INK, labelcolor=INK)
ax.annotate("", xy=(X_MAX + 30, -0.25), xytext=(X_MAX, -0.25), annotation_clip=False,
            arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.22", color=INK, lw=0.6))
ax.text(X_MAX + 45, -0.25, "time", ha="left", va="center", color=MUTED)

handles = [plt.Line2D([], [], color=c, lw=4, solid_capstyle="round") for c in (COMMANDED, OBSERVED, RECORDED)]
fig.legend(handles, ["commanded", "observed", "recorded"], loc="upper right", ncol=3, frameon=False, fontsize=7.5,
           handlelength=1.4, columnspacing=1.2, bbox_to_anchor=(0.985, 1.0), labelcolor=MUTED)
fig.subplots_adjust(left=0.13, right=0.95, top=0.87, bottom=0.13)
for suffix in ("svg", "pdf"):
    fig.savefig(HERE / f"training_window_span.{suffix}")
