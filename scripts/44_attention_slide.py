#!/usr/bin/env python3
"""Slide figure for the attention analysis, in the style of scripts/41_probe_slides.py.

Reads the numbers written by scripts/43_attention_feudal.py (run that first) and draws one 16:8 figure with
two panels for the presentation:
  left   after the Feudal Age click: share of the last layer's attention on the click itself vs. its even share
  right  right before the click: attention ÷ even share per action, layer 1 vs. layer 4

Outputs: figures/phase2/attention_feudal_slide.png / .svg (1920 x 968 px, same size as the probe slide figures)
Usage:   python scripts/44_attention_slide.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # only write image files, never open a window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
OUT = ROOT / "figures/phase2"
MIN_PT = 14                                # smallest text on a slide, same rule as Ralf's slide figures

# Colours and ink as in 41_probe_slides.py: blue = transformer, grey = reference lines
C_LAST, C_FIRST, C_EVEN = "#257de0", "#9cc5f2", "#555555"
INK, INK_2, GRID = "#191919", "#555555", "#e6e6e6"
ACTIONS = ["Villager", "House", "Lumber Camp", "Mill", "Loom"]      # the most common actions before the click


def spines(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> None:
    after = pd.read_csv(REPORTS / "attention_feudal.csv")
    actions = pd.read_csv(REPORTS / "attention_feudal_actions.csv").set_index("action").loc[ACTIONS]
    first, n = after.iloc[0], int(after["n_sessions"].iloc[0])

    plt.rcParams.update({"font.size": 16, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_2,
                         "ytick.color": INK_2, "axes.edgecolor": INK_2, "svg.fonttype": "none"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(16, 968 / 120), dpi=120, facecolor="white",
                                      gridspec_kw={"width_ratios": [1.1, 1.0], "wspace": 0.42})
    fig.subplots_adjust(left=0.075, right=0.975, top=0.90, bottom=0.2)

    # Left: after the click, the last layer keeps looking at the click itself
    left.fill_between(after["offset"], after["layer4_lo"], after["layer4_hi"], color=C_LAST, alpha=0.15, lw=0)
    left.plot(after["offset"], after["layer4"], "o-", color=C_LAST, lw=3, ms=10, mec="white", mew=2, zorder=4)
    left.plot(after["offset"], after["even_share"], color=C_EVEN, lw=2, ls=":")
    left.text(10, after["even_share"].iloc[-1] + 0.012, "even share", ha="right", va="bottom", fontsize=16,
              color=C_EVEN)
    left.annotate(f"{first['layer4']:.0%} of the attention on the click,\n"
                  f"{first['layer4'] / first['even_share']:.1f}× its even share",
                  xy=(1, first["layer4"]), xytext=(3.2, 0.36), fontsize=18, fontweight="bold",
                  arrowprops={"arrowstyle": "-", "color": INK, "lw": 1.5})
    last = after.iloc[-1]
    left.text(10, last["layer4"] - 0.035, f"still {last['layer4'] / last['even_share']:.1f}× after 10 decisions",
              ha="right", va="top", fontsize=16, color=C_LAST, fontweight="bold")
    left.set_xticks(range(1, 11))
    left.set_xlim(0.6, 10.4)
    left.set_ylim(0, 0.42)
    left.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    left.set_xlabel("Decisions after the Feudal Age click")
    left.set_ylabel("Attention on the click (last layer)")
    left.set_title("After the click: it keeps looking at the click", loc="left", fontsize=18, fontweight="bold", pad=14)

    # Right: right before the click, which actions get more than their share
    y = range(len(ACTIONS))[::-1]
    right.barh([v + 0.2 for v in y], actions["lift1"], height=0.38, color=C_FIRST, label="layer 1")
    right.barh([v - 0.2 for v in y], actions["lift4"], height=0.38, color=C_LAST, label="layer 4 (last)")
    right.axvline(1, color=C_EVEN, lw=2, ls=":")
    right.text(1.04, -0.62, "even share", fontsize=16, color=C_EVEN, va="center")
    for name in ("Mill", "Loom"):
        v = actions.at[name, "lift1"]
        right.text(v + 0.05, list(y)[ACTIONS.index(name)] + 0.2, f"{v:.1f}×", va="center", fontsize=16,
                   fontweight="bold", color=INK)
    v = actions.at["Villager", "lift4"]
    right.text(v + 0.05, list(y)[0] - 0.2, f"{v:.1f}×  ({actions.at['Villager', 'layer4']:.0%} of the attention)",
               va="center", fontsize=16, fontweight="bold", color=C_LAST)
    right.set_yticks(list(y), ACTIONS)
    right.set_xlim(0, 3.4)
    right.set_ylim(-0.85, len(ACTIONS) - 0.4)
    right.set_xlabel("Attention ÷ even share")
    right.legend(frameon=False, loc="center right", fontsize=16)
    right.set_title("Before the click: milestones, then villagers", loc="left", fontsize=18, fontweight="bold", pad=14)

    for ax in (left, right):
        ax.tick_params(labelsize=16, length=0)
        ax.grid(axis="x" if ax is right else "y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        spines(ax)
    fig.text(0.075, 0.015,
             f"Test split, {n} sessions aligned on their first Feudal Age command (as in H2 and the probe). "
             "Attention averaged over the 4 heads. Even share = 1 / positions\nthe model can see. Band: 95 % CI, "
             "bootstrap over sessions (1,000 resamples). Source: reports/attention_feudal*.csv.",
             fontsize=MIN_PT, color=INK_2, va="bottom", linespacing=1.35)

    fig.canvas.draw()
    sizes = [t.get_fontsize() for t in fig.findobj(plt.Text) if t.get_text().strip() and t.get_visible()]
    assert min(sizes) >= MIN_PT, f"text below {MIN_PT} pt: {min(sizes)}"
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"attention_feudal_slide.{ext}", dpi=120, facecolor="white")
    print(f"smallest text {min(sizes):g} pt; wrote figures/phase2/attention_feudal_slide.png/.svg")


if __name__ == "__main__":
    main()
