#!/usr/bin/env python3
"""Slide versions of the age-probe figures (16:9, 1920 x 1080 px, no text below 14 pt).

Every number is read from the reports written by scripts/40_probe_age.py, nothing is hardcoded:
  reports/probe_age.csv      balanced accuracy per layer and baselines (label age_prev)
  reports/probe_feudal.csv   share "Feudal or later" per offset around the Feudal Age command, with n
  reports/ageup_check.md     median command -> reached gap in steps (the shaded "age-up in progress")

Outputs figures/phase2/probe_layers_slide.png/.svg and probe_feudal_slide.png/.svg; prints every value used.
The titles are neutral; the two takeaway titles to choose from are proposed in reports/probe_age.md.
Usage: python scripts/41_probe_slides.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
OUT = ROOT / "figures" / "phase2"
MIN_PT = 14
TITLE_LAYERS = "Probing the hidden states for the current age"
TITLE_FEUDAL = "Current age read from the hidden state around the Feudal Age command"
LAYER_LABELS = ["embedding", "block 1", "block 2", "block 3", "block 4"]

C_LABEL, C_PROBE, C_CLOCK = "#191919", "#257de0", "#f47230"
INK, INK_2, GRID, SHADE = "#191919", "#555555", "#e6e6e6", "#ededed"


def median_gap(age: str = "Feudal Age") -> float:
    """Median command -> reached gap in steps from reports/ageup_check.md (same parser as 23_ageup_slide.py)."""
    for line in (REPORTS / "ageup_check.md").read_text(encoding="utf-8").splitlines():
        if line.startswith(f"| {age} |"):
            return float([c.strip() for c in line.strip("|").split("|")][6].split()[0])
    raise ValueError(f"{age} not found in reports/ageup_check.md")


def setup() -> plt.Figure:
    plt.rcParams.update({"font.size": 16, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_2,
                         "ytick.color": INK_2, "axes.edgecolor": INK_2, "svg.fonttype": "none"})
    return plt.figure(figsize=(16, 9), dpi=120, facecolor="white")  # 1920 x 1080 px


def finish(fig: plt.Figure, name: str) -> None:
    fig.canvas.draw()
    sizes = [t.get_fontsize() for t in fig.findobj(plt.Text) if t.get_text().strip() and t.get_visible()]
    assert min(sizes) >= MIN_PT, f"text below {MIN_PT} pt: {min(sizes)}"
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=120, facecolor="white")
    plt.close(fig)
    print(f"  smallest text {min(sizes):g} pt; wrote figures/phase2/{name}.png/.svg (1920 x 1080 px)\n")


def spines(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def slide_layers() -> None:
    res = pd.read_csv(REPORTS / "probe_age.csv")
    res = res[res["label"] == "age_prev"]
    probes = res[res["method"] == "probe"].sort_values("layer")
    clock = res[res["method"] == "clock"].iloc[0]
    major = res[res["method"] == "majority"].iloc[0]
    best = probes[probes["best_by_val_cv"]].iloc[0]
    n_rows, n_sess = int(clock["n_test_rows"]), int(clock["n_test_sessions"])
    print("Layers slide, values from reports/probe_age.csv (label age_prev):")
    for _, r in probes.iterrows():
        print(f"  layer {int(r['layer'])}: {r['bal_acc']:.1%} [{r['ci_lo']:.1%}, {r['ci_hi']:.1%}]")
    print(f"  clock {clock['bal_acc']:.1%} [{clock['ci_lo']:.1%}, {clock['ci_hi']:.1%}], majority "
          f"{major['bal_acc']:.1%}; best layer (val CV) {int(best['layer'])}; n = {n_rows} steps, {n_sess} sessions")

    fig = setup()
    ax = fig.subplots()
    fig.subplots_adjust(left=0.085, right=0.97, top=0.80, bottom=0.21)
    ax.axhspan(clock["ci_lo"], clock["ci_hi"], color=C_CLOCK, alpha=0.12, lw=0)
    ax.axhline(clock["bal_acc"], color=C_CLOCK, lw=2.4, ls=(0, (5, 3)))
    ax.axhline(major["bal_acc"], color=INK_2, lw=2, ls=":")
    x = probes["layer"].to_numpy()
    ax.errorbar(x, probes["bal_acc"], yerr=[probes["bal_acc"] - probes["ci_lo"], probes["ci_hi"] - probes["bal_acc"]],
                fmt="o-", color=C_PROBE, lw=3, ms=13, mec="white", mew=2, capsize=6, elinewidth=2, zorder=4)
    for xi, v in zip(x, probes["bal_acc"]):
        ax.text(xi, v + 0.035, f"{v:.0%}", ha="center", va="bottom", fontsize=18, color=C_PROBE, fontweight="bold")
    # baseline labels right on the lines (short legend)
    ax.text(-0.25, clock["bal_acc"] - 0.03, f"clock baseline (age by game minute): {clock['bal_acc']:.0%}",
            fontsize=16, color=C_CLOCK, va="top")
    ax.text(-0.25, major["bal_acc"] + 0.02, f"majority class: {major['bal_acc']:.0%}", fontsize=16, color=INK_2,
            va="bottom")
    # key number: lead of the best layer over the clock
    bx, lead = float(best["layer"]) + 0.22, (best["bal_acc"] - clock["bal_acc"]) * 100
    ax.annotate("", xy=(bx, best["bal_acc"]), xytext=(bx, clock["bal_acc"]),
                arrowprops={"arrowstyle": "|-|", "color": INK, "lw": 2, "mutation_scale": 6})
    ax.text(bx - 0.08, (best["bal_acc"] + clock["bal_acc"]) / 2 - 0.005, f"+{lead:.0f} pp\nover the clock",
            fontsize=18, fontweight="bold", color=INK, ha="right", va="center", linespacing=1.2)
    print(f"  annotated: best layer - clock = {lead:.1f} pp")

    ax.set_xticks(x, [f"{int(i)}\n{LAYER_LABELS[int(i)]}" for i in x])
    ax.set_xlim(-0.35, 4.45)
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.tick_params(labelsize=16, length=0)
    ax.set_ylabel("Balanced accuracy (test)", fontsize=16)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    spines(ax)
    fig.suptitle(TITLE_LAYERS, x=0.085, y=0.955, ha="left", fontsize=24, fontweight="bold")
    fig.legend([plt.Line2D([], [], color=C_PROBE, lw=3, marker="o", ms=11)],
               ["Linear probe on each layer's output (bars: 95 % CI)"], loc="upper left", frameon=False,
               fontsize=16, bbox_to_anchor=(0.078, 0.9))
    fig.text(0.085, 0.015,
             f"Label: age at the last step the model has seen (age_prev; Dark, Feudal, Castle, Imperial). "
             f"Multinomial logistic regression, balanced class weights,\ntrained on the val split, evaluated on "
             f"the test split (n = {n_rows:,} steps, {n_sess} sessions). Balanced accuracy, 95 % CI: bootstrap "
             f"over test sessions\n(1,000 resamples). Clock: most common age per game minute in val. Source: "
             f"reports/probe_age.csv.",
             fontsize=MIN_PT, color=INK_2, va="bottom", linespacing=1.35)
    finish(fig, "probe_layers_slide")


def slide_feudal() -> None:
    t = pd.read_csv(REPORTS / "probe_feudal.csv")
    gap = median_gap()
    best = int(t["probe_layer"].iloc[0])
    n_anchor = int(t["n_sessions_anchor"].iloc[0])
    print("Feudal slide, values from reports/probe_feudal.csv and reports/ageup_check.md:")
    print(f"  probe layer {best}; {n_anchor} anchored sessions; n per offset {t['n'].min()}..{t['n'].max()}; "
          f"shading 1..{gap:g} (median gap)")
    # key number: the offset where the clock is furthest from the label
    dev = (t["clock_share"] - t["label_share"]).abs()
    k = int(dev.idxmax())
    row = t.loc[k]
    print(f"  largest clock - label gap at offset {int(row['offset']):+d} (n = {int(row['n'])}): label "
          f"{row['label_share']:.1%}, probe {row['probe_share']:.1%}, clock {row['clock_share']:.1%}")
    mad_p = (t["probe_share"] - t["label_share"]).abs().max()
    print(f"  largest probe - label gap over all offsets: {mad_p * 100:.1f} pp")

    fig = setup()
    gs = fig.add_gridspec(2, 1, height_ratios=[5, 1], hspace=0.12)
    ax = fig.add_subplot(gs[0])
    axn = fig.add_subplot(gs[1], sharex=ax)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.79, bottom=0.2)
    ax.axvspan(1, gap, color=SHADE, lw=0, zorder=0)
    ax.axvline(0, color=INK_2, lw=1.2, zorder=1)
    for key, color, lw in (("clock", C_CLOCK, 2.6), ("label", C_LABEL, 2.6), ("probe", C_PROBE, 2.6)):
        ax.fill_between(t["offset"], t[f"{key}_lo"], t[f"{key}_hi"], color=color, alpha=0.12, lw=0, zorder=2)
        ax.plot(t["offset"], t[f"{key}_share"], color=color, lw=lw, zorder=3, solid_capstyle="round")
    off = row["offset"]
    for key, color in (("clock", C_CLOCK), ("label", C_LABEL), ("probe", C_PROBE)):
        ax.plot([off], [row[f"{key}_share"]], "o", ms=11, color=color, mec="white", mew=2, zorder=5)
    ax.annotate(f"{int(off)} decisions after the click:\nclock {row['clock_share']:.0%},  "
                f"label {row['label_share']:.0%},  probe {row['probe_share']:.0%}",
                xy=(off, row["clock_share"]), xytext=(off + 6.5, 0.36), fontsize=18, fontweight="bold",
                color=INK, va="center", linespacing=1.3,
                arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 1.2, "shrinkB": 7})
    ax.set_ylim(0, 1.04)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel('Share "Feudal or later"', fontsize=16)
    ax.tick_params(labelsize=16, length=0, labelbottom=False)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    spines(ax)

    axn.bar(t["offset"], t["n"], width=0.8, color="#b3b3b3", lw=0)
    axn.set_ylim(0, t["n"].max() * 1.05)
    axn.set_yticks([0, int(t["n"].max())])
    axn.set_ylabel("n", fontsize=16, rotation=0, ha="right", va="center")
    ticks = list(range(-10, 31, 5))
    axn.set_xticks(ticks, [str(x).replace("-", "−") for x in ticks])
    ax.text(-0.4, 0.97, "Feudal Age\nclicked", ha="right", va="top", fontsize=16, color=INK_2, linespacing=1.2)
    axn.set_xlim(t["offset"].min() - 0.5, t["offset"].max() + 0.5)
    axn.tick_params(labelsize=16, length=0)
    spines(axn)
    fig.supxlabel("Decisions relative to the Feudal Age command (0 = the click is the predicted step)", fontsize=16, y=0.125)

    fig.suptitle(TITLE_FEUDAL, x=0.085, y=0.955, ha="left", fontsize=24, fontweight="bold")
    handles = [plt.Line2D([], [], color=C_LABEL, lw=2.6), plt.Line2D([], [], color=C_PROBE, lw=2.6),
               plt.Line2D([], [], color=C_CLOCK, lw=2.6), Patch(color=SHADE)]
    fig.legend(handles, ["Label (age_prev)", f"Probe (layer {best})", "Clock baseline",
                         "age-up in progress (median)"], loc="upper left", ncol=4, frameon=False, fontsize=16,
               bbox_to_anchor=(0.078, 0.9), handlelength=1.8, columnspacing=2)
    fig.text(0.085, 0.012,
             f"Test split, {n_anchor} sessions aligned on their first Feudal Age research command (as in the H2 "
             f"view). Lines: share of sessions classified Feudal Age\nor later per offset; bands: 95 % CI, "
             f"bootstrap over sessions (1,000 resamples). Probe and clock as on the previous slide.\nShading: "
             f"median command-to-reached gap. Source: reports/probe_feudal.csv, reports/ageup_check.md.",
             fontsize=MIN_PT, color=INK_2, va="bottom", linespacing=1.35)
    finish(fig, "probe_feudal_slide")


def main() -> None:
    slide_layers()
    slide_feudal()


if __name__ == "__main__":
    main()
