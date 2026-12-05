"""Slide version of the H2 figure (top-1 error around the age-up command), Feudal and Castle only.

The full figure of 21_ageup_view.py stays as it is (supplement). This one is 16:9 at 1920 x 1080 px with
no text below 14 pt, and every number is read from the reports, not hardcoded:
  reports/h2_ageup.csv            per-offset error, CI and n (written by 21_ageup_view.py)
  reports/ageup_check.md          median command -> reached gap in steps (the shaded "age-up in progress")
  reports/h2_drilldown_<age>.md   hit rate of the click (offset 0), used to cross-check the CSV

Window means ("lead") are pooled over all steps in the window: per-offset error weighted by n, which equals
the pooled mean of 21_ageup_view.py because every session contributes at most one step per offset.

Outputs figures/phase1/h2_ageup_error_slide.png and .svg; prints every value it uses.
Usage: python scripts/23_ageup_slide.py
"""
from __future__ import annotations

import re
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
OUT = ROOT / "figures" / "phase1" / "h2_ageup_error_slide"
# panel: (age name in the CSV, short name, "after" window)
PANELS = [("Feudal Age", "Feudal", (1, 10)), ("Castle Age", "Castle", (1, 8))]
BEFORE = (-10, -1)
XLIM = (-10, 30)
TITLE = ("After the age-up click both models fail more often – "
         "after Feudal the transformer loses almost half of its lead")
MIN_PT = 14

C_TF, C_TRI = "#257de0", "#f47230"
INK, INK_2, GRID, SHADE = "#191919", "#555555", "#e6e6e6", "#ededed"


def median_gap(age: str) -> float:
    """Median command -> reached gap in steps from the anchor table in reports/ageup_check.md."""
    for line in (REPORTS / "ageup_check.md").read_text(encoding="utf-8").splitlines():
        if line.startswith(f"| {age} |"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            return float(cells[6].split()[0])  # "gap steps, median [IQR]"
    raise ValueError(f"{age} not found in reports/ageup_check.md")


def drilldown_hits(short: str) -> dict[str, tuple[int, int]]:
    """(hits, n) of the click for both models from the D table of the drill-down report."""
    text = (REPORTS / f"h2_drilldown_{short.lower()}.md").read_text(encoding="utf-8")
    d = text.split("## D)", 1)[1]
    out = {}
    for model in ("Transformer", "Trigram"):
        row = next(line for line in d.splitlines() if line.startswith(f"| {model} |"))
        k, n = re.search(r"\((\d+)/(\d+)\)", row.split("|")[4]).groups()  # column "rank 1"
        out[model] = (int(k), int(n))
    return out


def window_mean(t: pd.DataFrame, col: str, lo: int, hi: int) -> tuple[float, int]:
    w = t[(t["offset"] >= lo) & (t["offset"] <= hi)]
    return float((w[col] * w["n"]).sum() / w["n"].sum()), int(w["n"].sum())


def main() -> None:
    table = pd.read_csv(REPORTS / "h2_ageup.csv")
    plt.rcParams.update({"font.size": 16, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_2,
                         "ytick.color": INK_2, "axes.edgecolor": INK_2, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")  # 1920 x 1080 px
    axes = fig.subplots(1, 2, sharey=True, gridspec_kw={"wspace": 0.05})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.79, bottom=0.235)

    print(f"Values used (from {', '.join(p.name for p in (REPORTS / 'h2_ageup.csv', REPORTS / 'ageup_check.md'))}"
          f" and the drill-down reports):")
    leads, n_sessions = {}, {}
    for ax, (age, short, after) in zip(axes, PANELS):
        t = table[table["age"] == age]
        n_sessions[short] = int(t.loc[t["offset"] == 0, "n"].iloc[0])
        gap = median_gap(age)
        shown = t[t["shown"] & t["offset"].between(*XLIM)].set_index("offset").reindex(range(XLIM[0], XLIM[1] + 1))
        line = shown.drop(columns=["age", "shown"]).astype(float)
        line.loc[0] = np.nan

        ax.axvspan(1, gap, color=SHADE, lw=0, zorder=0)
        ax.axvline(0, color=INK_2, lw=1.2, zorder=1)
        for key, color in (("tf_top1", C_TF), ("tri_top1", C_TRI)):
            ax.fill_between(line.index, line[f"{key}_lo"], line[f"{key}_hi"], color=color, alpha=0.13, lw=0,
                            zorder=2)
            ax.plot(line.index, line[f"{key}_err"], color=color, lw=2.6, zorder=3, solid_capstyle="round")
            ax.plot([0], [shown.loc[0, f"{key}_err"]], "o", ms=12, color=color, mec="white", mew=2, zorder=5,
                    clip_on=False)

        # lead = trigram error - transformer error, pooled over the window; drawn as a bracket at the window end
        vals = {}
        for name, (lo, hi) in (("before", BEFORE), ("after", after)):
            tf, n = window_mean(t, "tf_top1_err", lo, hi)
            tri, _ = window_mean(t, "tri_top1_err", lo, hi)
            vals[name] = (tf, tri, n)
            for v, c in ((tf, C_TF), (tri, C_TRI)):
                ax.hlines(v, lo - 0.4, hi + 0.4, color=c, lw=1.6, ls=(0, (5, 3)), zorder=4)
            x = hi + 0.6
            ax.annotate("", xy=(x, tri), xytext=(x, tf), zorder=6,
                        arrowprops={"arrowstyle": "|-|", "color": INK, "lw": 1.8, "mutation_scale": 5})
        lb, la = (vals["before"][1] - vals["before"][0]) * 100, (vals["after"][1] - vals["after"][0]) * 100
        leads[short] = (lb, la)
        ax.text(0.99, 0.985, f"Transformer lead: {lb:.1f} → {la:.1f} pp", transform=ax.transAxes,
                ha="right", va="top", fontsize=16, color=INK, fontweight="bold")
        ax.text(0.99, 0.925, f"mean over offsets {BEFORE[0]}..{BEFORE[1]} vs. +{after[0]}..+{after[1]}",
                transform=ax.transAxes, ha="right", va="top", fontsize=MIN_PT, color=INK_2)

        # the click itself (offset 0): hit rate = 1 - error, cross-checked with the drill-down report
        hit_tf, hit_tri = 1 - shown.loc[0, "tf_top1_err"], 1 - shown.loc[0, "tri_top1_err"]
        dd = drilldown_hits(short)
        for model, h in (("Transformer", hit_tf), ("Trigram", hit_tri)):
            k, n = dd[model]
            assert abs(k / n - h) < 1e-3, f"{short} {model}: CSV {h:.4f} vs drill-down {k}/{n}"
        label_xy, junction = (12, 0.2), (1.5, 0.2)
        ax.text(*label_xy, f"Click itself predicted:\ntransformer {hit_tf:.0%}, trigram {hit_tri:.0%}",
                fontsize=16, color=INK, va="center", ha="left", linespacing=1.3)
        # leader: horizontal from the label to a junction, then one line to each dot (drawn under the dots,
        # so they end at the dot's edge)
        ax.plot([label_xy[0] - 0.3, junction[0]], [label_xy[1]] * 2, color=INK_2, lw=1.2, zorder=4.5)
        for key in ("tf_top1", "tri_top1"):
            ax.plot([junction[0], 0], [junction[1], shown.loc[0, f"{key}_err"]], color=INK_2, lw=1.2,
                    zorder=4.5, clip_on=False)

        ax.set_title(f"{age}  (n = {n_sessions[short]} sessions)", loc="left", fontsize=20, color=INK, pad=12)
        ax.set_xlim(XLIM[0] - 0.5, XLIM[1] + 0.5)
        ticks = list(range(XLIM[0], XLIM[1] + 1, 10))
        ax.set_xticks(ticks, [f"{x}\nage-up\nclicked" if x == 0 else str(x).replace("-", "\u2212") for x in ticks])
        ax.set_ylim(0, 1.05)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.tick_params(labelsize=16, length=0)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        print(f"  {age}: n sessions at offset 0 = {n_sessions[short]}; shading 1..{gap:g} "
              f"(median gap, ageup_check.md)")
        for name, (lo, hi) in (("before", BEFORE), ("after", after)):
            tf, tri, n = vals[name]
            print(f"    {name:6s} offsets {lo:+d}..{hi:+d}: transformer {tf:.1%}, trigram {tri:.1%}, "
                  f"lead {(tri - tf) * 100:.1f} pp (n = {n} steps)")
        print(f"    click: transformer {hit_tf:.1%} ({dd['Transformer'][0]}/{dd['Transformer'][1]}), "
              f"trigram {hit_tri:.1%} ({dd['Trigram'][0]}/{dd['Trigram'][1]}) - CSV and drill-down agree")

    axes[0].set_ylabel("Top-1 error rate", fontsize=16)
    fig.supxlabel("Decisions relative to the age-up command", fontsize=16, y=0.115)
    fig.suptitle(TITLE, x=0.065, y=0.965, ha="left", fontsize=24, fontweight="bold", wrap=True)
    handles = [plt.Line2D([], [], color=C_TF, lw=2.6), plt.Line2D([], [], color=C_TRI, lw=2.6),
               Patch(color=SHADE)]
    fig.legend(handles, ["Transformer", "Trigram", "age-up in progress (median)"], loc="upper left", ncol=3,
               frameon=False, fontsize=16, bbox_to_anchor=(0.058, 0.9), handlelength=1.8, columnspacing=2)
    nf, nc = n_sessions["Feudal"], n_sessions["Castle"]
    fig.text(0.065, 0.015,
             f"Test split, sessions aligned on their first age-up command (Feudal n = {nf}, Castle n = {nc}). "
             f"Lines: top-1 error per offset; bands: 95 % CI,\nbootstrap over sessions (1,000 resamples); "
             f"offsets with n < 20 hidden. Dashed: mean error over the window; brackets: lead = trigram − "
             f"transformer.\nDots at 0: the age-up action itself. Source: reports/h2_ageup.csv, "
             f"reports/ageup_check.md, reports/h2_drilldown_*.md.",
             fontsize=MIN_PT, color=INK_2, va="bottom", linespacing=1.35)

    fig.canvas.draw()
    sizes = [t.get_fontsize() for t in fig.findobj(plt.Text) if t.get_text().strip() and t.get_visible()]
    assert min(sizes) >= MIN_PT, f"text below {MIN_PT} pt: {min(sizes)}"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=120, facecolor="white")
    plt.close(fig)
    lf = leads["Feudal"]
    print(f"\nTitle check: Feudal lead {lf[0]:.1f} -> {lf[1]:.1f} pp, i.e. {1 - lf[1] / lf[0]:.0%} of it lost "
          f"('almost half'); Castle lead {leads['Castle'][0]:.1f} -> {leads['Castle'][1]:.1f} pp.")
    print(f"Smallest text: {min(sizes):g} pt. Wrote {OUT.relative_to(ROOT)}.png/.svg (1920 x 1080 px).")


if __name__ == "__main__":
    main()
