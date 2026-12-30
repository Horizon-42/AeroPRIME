"""The paper's figures of the base's holdout (prior design D261, `prior_holdout`): (a) each configuration's
learning-rate range test — its smoothed loss against the learning rate, the smallest smoothed loss and the chosen
learning rate (a tenth of it, dashed) marked (dots); (b) each first-seed run's loss per step on the selection days (the paper's "validation") against the epoch.

    python docs/paper_materials/prior/scripts/holdout_figures.py \
        4dTrajectory/outputs/POOLED/prior/prior_holdout_b2_20261101 docs/paper_materials/prior/holdout
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# thesis figure font: Arial for text and math
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.cal": "cmsy10", "mathtext.fallback": "stixsans"})

#: Categorical slots 1-5 (dataviz reference palette, light), in the configurations' order: colour follows the entity.
COLOURS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100", "E": "#e87ba4"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
#: The smoothing of `prior.train.smoothed` (mirror: the figure reads JSON only, no torch import).
SMOOTHING = 0.98
#: Panel (b)'s loss axis: the first epochs (above 1.4) are cut, so the ends of the runs can be told apart.
SELECT_LOW, SELECT_HIGH, LABEL_GAP = 1.0, 1.4, 0.014


def smoothed(losses: list[float]) -> list[float]:
    average, out = 0.0, []
    for k, loss in enumerate(losses, start=1):
        average = SMOOTHING * average + (1.0 - SMOOTHING) * loss
        out.append(average / (1.0 - SMOOTHING ** k))
    return out


def style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def main(campaign: Path, out: Path) -> None:
    record = json.loads((campaign / "campaign.json").read_text())
    configurations, first = record["configurations"], record["seeds"][0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    ends: dict[str, tuple[int, float]] = {}
    for c in configurations:
        test = json.loads((campaign / c / "lr_range" / "lr_range.json").read_text())
        rows = [r for r in test["rows"] if r["loss"] == r["loss"] and abs(r["loss"]) != float("inf")]
        rates = [r["learning_rate"] for r in rows]
        smooth = smoothed([r["loss"] for r in rows])
        left.plot(rates, smooth, color=COLOURS[c], linewidth=1.6, label=c)
        left.plot(test["at_learning_rate"], test["smallest_smoothed_loss"], "o", color=COLOURS[c], markersize=5,
                  markeredgecolor="white", markeredgewidth=1.0)
        left.axvline(test["chosen_learning_rate"], color=COLOURS[c], linewidth=0.9, linestyle=(0, (3, 2)))
        history = json.loads((campaign / c / f"s{first}" / "history.json").read_text())
        epochs = [row["epoch"] for row in history["epochs"]]
        right.plot(epochs, [row["select_loss_per_step"] for row in history["epochs"]], color=COLOURS[c],
                   linewidth=1.6, label=c)
        ends[c] = (epochs[-1], history["epochs"][-1]["select_loss_per_step"])
    # the end labels, moved apart where two runs end closer than LABEL_GAP (the lines stay where they are)
    right.set_ylim(SELECT_LOW, SELECT_HIGH)
    placed = -float("inf")
    for c, (epoch, loss) in sorted(ends.items(), key=lambda item: item[1][1]):
        placed = max(loss, placed + LABEL_GAP)
        right.annotate(c, (epoch, loss), xytext=(epoch + 2, placed), textcoords="data", va="center", fontsize=8,
                       color=INK)
    left.set_xscale("log")
    low = min(json.loads((campaign / c / "lr_range" / "lr_range.json").read_text())["smallest_smoothed_loss"]
              for c in configurations)
    left.set_ylim(low * 0.8, low * 6)
    left.set_xlabel("learning rate", fontsize=9, color=INK)
    left.set_ylabel("training loss per step (smoothed)", fontsize=9, color=INK)
    left.set_title("(a) learning-rate range test", fontsize=9, color=INK, loc="left")
    right.set_xlabel("epoch", fontsize=9, color=INK)
    right.set_ylabel("validation loss per step", fontsize=9, color=INK)
    right.set_title("(b) validation loss, first seed", fontsize=9, color=INK, loc="left")
    for ax in (left, right):
        style(ax)
    left.legend(fontsize=8, frameon=False, ncol=len(configurations), loc="upper left")
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".svg"):
        fig.savefig(out.with_suffix(suffix))
    print(out.with_suffix(".pdf"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
