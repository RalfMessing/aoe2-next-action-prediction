"""Phase I, hypothesis H2: does the error rate change around the age-up? (test split only)

Aligns every test session on its age-up *command* (first step whose true action is researching the age,
see reports/ageup_check.md) and plots the top-1 error rate of the transformer and the trigram reference
per offset (decisions relative to the command), with 95 % bootstrap CIs over sessions.

Outputs
  figures/phase1/h2_ageup_error.png / .svg   3 small multiples (Feudal, Castle, Imperial)
  reports/h2_ageup.csv                       per age and offset: n, top-1 and top-5 error with CIs
  stdout                                     skipped sessions; mean error before (-10..-1) vs. after (+1..+10)

Not done on purpose: alignment on the "reached" anchor. The pipeline defines "reached" as command + fixed
research time, so that view would only shift the same curve.

Usage: python scripts/21_ageup_view.py [--predictions PATH] [--resamples 1000] [--seed 42]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# (name, true_token of the age tech, median command -> reached gap in steps from reports/ageup_check.md)
AGES = [("Feudal Age", 26, 4.0), ("Castle Age", 29, 8.0), ("Imperial Age", 60, 13.5)]
OFFSETS = np.arange(-20, 41)
MIN_N = 20
WINDOWS = {"before": (-10, -1), "after": (1, 10)}
# Errors: transformer / trigram, top-1 / top-5 (1 - hit flag)
METRICS = {"tf_top1": "is_top1", "tri_top1": "tri_is_top1", "tf_top5": "is_top5", "tri_top5": "tri_is_top5"}

# Colors: categorical slots 1-2 of the reference palette (validated pair), recessive inks for the rest
C_TF, C_TRI = "#257de0", "#f47230"
INK, INK_2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#efefef"


def session_matrix(df: pd.DataFrame, cmd_step: pd.Series, col: str) -> np.ndarray:
    """(sessions x offsets) array of 0/1 errors, NaN where the session has no step at that offset."""
    d = df[df["session_id"].isin(cmd_step.index)]
    off = d["step"].to_numpy() - cmd_step.loc[d["session_id"]].to_numpy()
    keep = (off >= OFFSETS[0]) & (off <= OFFSETS[-1])
    rows = pd.Index(cmd_step.index).get_indexer(d["session_id"].to_numpy()[keep])
    m = np.full((len(cmd_step), len(OFFSETS)), np.nan)
    m[rows, off[keep] - OFFSETS[0]] = 1.0 - d[col].to_numpy()[keep].astype(float)
    return m


def boot_idx(n_sessions: int, resamples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_sessions, size=(resamples, n_sessions))


def per_offset(m: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean error per offset and percentile CI from resampling whole sessions."""
    with np.errstate(invalid="ignore"), np.errstate(divide="ignore"):
        err = np.nansum(m, 0) / np.sum(~np.isnan(m), 0)
        s = np.nansum(m[idx], 1) / np.sum(~np.isnan(m[idx]), 1)  # (resamples, offsets)
    lo, hi = np.nanpercentile(s, [2.5, 97.5], axis=0)
    return err, lo, hi


def window_mean(m: np.ndarray, rows: np.ndarray | slice, lo: int, hi: int) -> np.ndarray | float:
    """Pooled error over all steps of the given sessions with lo <= offset <= hi."""
    w = m[rows][..., lo - OFFSETS[0]: hi - OFFSETS[0] + 1]
    return np.nansum(w, axis=(-2, -1)) / np.sum(~np.isnan(w), axis=(-2, -1))


def ci(a: np.ndarray) -> str:
    lo, hi = np.percentile(a, [2.5, 97.5])
    return f"[{lo:6.1%}, {hi:6.1%}]"


def plot(table: pd.DataFrame, overall_tf: float, n_sessions: dict[str, int], out: Path) -> None:
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK_2, "ytick.color": INK_2, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(12, 4.6), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[4, 1], hspace=0.08, wspace=0.1)
    ax0 = None
    n_max = table["n"].max()
    for j, (name, _, gap) in enumerate(AGES):
        ax = fig.add_subplot(gs[0, j], sharey=ax0)
        ax0 = ax0 or ax
        axn = fig.add_subplot(gs[1, j], sharex=ax)
        t = table[(table["age"] == name) & table["shown"]].set_index("offset").reindex(OFFSETS)
        line = t.drop(columns=["age", "shown"]).astype(float)
        line.loc[0] = np.nan  # offset 0 (the age-up action itself) is drawn as a separate point

        ax.axvspan(1, gap, color=SHADE, zorder=0, lw=0,
                   label=f"researching (median gap to 'reached': {', '.join(f'{g:g}' for *_, g in AGES)} steps)")
        ax.axhline(overall_tf, color=C_TF, lw=1, ls=(0, (4, 3)), alpha=0.8, zorder=1,
                   label=f"transformer mean, all test steps ({overall_tf:.0%})")
        ax.axvline(0, color=INK_2, lw=1, zorder=1)
        ax.text(0.6, 0.06, "age-up clicked", rotation=90, fontsize=7.5, color=INK_2, va="bottom",
                transform=ax.get_xaxis_transform())
        for key, color, label, dx in [("tf_top1", C_TF, "Transformer", -0.35), ("tri_top1", C_TRI, "Trigram", 0.35)]:
            ax.fill_between(OFFSETS, line[f"{key}_lo"], line[f"{key}_hi"], color=color, alpha=0.15, lw=0,
                            zorder=2)
            ax.plot(OFFSETS, line[f"{key}_err"], color=color, lw=1.5, label=label, zorder=3,
                    solid_capstyle="round")
            if not np.isnan(t.loc[0, f"{key}_err"]):
                y = t.loc[0, f"{key}_err"]
                ax.errorbar([dx], [y], yerr=[[y - t.loc[0, f"{key}_lo"]], [t.loc[0, f"{key}_hi"] - y]],
                            fmt="o", ms=6, color=color, mec="white", mew=1.5, elinewidth=1.2, capsize=0,
                            zorder=4, clip_on=False)
        title = name if name != "Imperial Age" else f"{name} (n = {n_sessions[name]} sessions)"
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_ylim(0, 1.04)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelbottom=False, length=0)
        if j:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Top-1 error rate")
        axn.bar(OFFSETS, t["n"].fillna(0), width=0.8, color="#b3b3b3", lw=0)
        axn.set_ylim(0, n_max * 1.05)
        axn.set_xlim(OFFSETS[0] - 0.5, OFFSETS[-1] + 0.5)
        axn.set_xticks(np.arange(-20, 41, 10))
        axn.set_yticks([0, n_max])
        axn.tick_params(length=0, labelleft=j == 0)
        if j == 0:
            axn.set_ylabel("n", rotation=0, ha="right", va="center")
        for a in (ax, axn):
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
    fig.supxlabel("Decisions relative to the age-up command (offset 0 = the age-up action itself, drawn as a "
                  "point)", fontsize=9, y=0.0)
    handles, labels = ax0.get_legend_handles_labels()
    order = [labels.index(k) for k in ("Transformer", "Trigram")] + [i for i, k in enumerate(labels)
                                                                     if k not in ("Transformer", "Trigram")]
    labels = [f"{k} top-1 error (band: 95 % CI, bootstrap over sessions)" if k in ("Transformer", "Trigram")
              else k for k in labels]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", ncol=2,
               frameon=False, fontsize=8, bbox_to_anchor=(0.06, 1.075))
    fig.suptitle("Top-1 error around the age-up command (test split)", x=0.065, ha="left", fontsize=11,
                 y=1.12, fontweight="bold")
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, default=ROOT / "data" / "processed" / "predictions.parquet")
    ap.add_argument("--fig", type=Path, default=ROOT / "figures" / "phase1" / "h2_ageup_error.png")
    ap.add_argument("--csv", type=Path, default=ROOT / "reports" / "h2_ageup.csv")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_parquet(args.predictions)
    df = df[df["split"] == "test"].reset_index(drop=True)
    n_all = df["session_id"].nunique()
    overall_tf = 1.0 - df["is_top1"].mean()
    print(f"Test split: {len(df):,} steps, {n_all} sessions. Transformer mean top-1 error {overall_tf:.1%}, "
          f"trigram {1 - df['tri_is_top1'].mean():.1%}.\n")

    tables, summary, n_sessions = [], [], {}
    for k, (name, token, _) in enumerate(AGES):
        cmd_step = df[df["true_token"] == token].groupby("session_id")["step"].min().sort_index()
        n_sessions[name] = len(cmd_step)
        print(f"{name}: {len(cmd_step)} sessions with command anchor, {n_all - len(cmd_step)} skipped (no command).")
        mats = {key: session_matrix(df, cmd_step, col) for key, col in METRICS.items()}
        idx = boot_idx(len(cmd_step), args.resamples, args.seed + k)
        t = pd.DataFrame({"age": name, "offset": OFFSETS,
                          "n": np.sum(~np.isnan(mats["tf_top1"]), 0)})
        for key, m in mats.items():
            t[f"{key}_err"], t[f"{key}_lo"], t[f"{key}_hi"] = per_offset(m, idx)
        t["shown"] = t["n"] >= MIN_N
        tables.append(t)

        # before/after windows, same bootstrap samples for both models -> CI of the difference
        res = {}
        for key in ("tf_top1", "tri_top1"):
            for w, (lo, hi) in WINDOWS.items():
                res[key, w] = (window_mean(mats[key], slice(None), lo, hi), window_mean(mats[key], idx, lo, hi))
        summary.append((name, res))

    table = pd.concat(tables, ignore_index=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(args.csv, index=False)
    plot(table, overall_tf, n_sessions, args.fig)
    hidden = table.loc[~table["shown"]].groupby("age")["offset"].agg(lambda s: f"{s.min()}..{s.max()}" if len(s) else "")
    print("Hidden offsets (n < 20): " + ", ".join(f"{a} {v} ({(~table[table.age == a].shown).sum()})"
                                                   for a, v in hidden.items()) + "\n")

    print("Mean top-1 error, offsets -10..-1 (before) vs. +1..+10 (after), 95 % CI over sessions:")
    print(f"{'':13s} {'model':11s} {'before':>24s} {'after':>24s} {'after - before':>26s}")
    for name, res in summary:
        for key, label in [("tf_top1", "Transformer"), ("tri_top1", "Trigram")]:
            (b, bs), (a, as_) = res[key, "before"], res[key, "after"]
            print(f"{name:13s} {label:11s} {b:6.1%} {ci(bs)} {a:6.1%} {ci(as_)} {a - b:+7.1%} {ci(as_ - bs)}")
        gb = res["tri_top1", "before"][0] - res["tf_top1", "before"][0]
        ga = res["tri_top1", "after"][0] - res["tf_top1", "after"][0]
        gbs = res["tri_top1", "before"][1] - res["tf_top1", "before"][1]
        gas = res["tri_top1", "after"][1] - res["tf_top1", "after"][1]
        d = gas - gbs
        lo, hi = np.percentile(d, [2.5, 97.5])
        verdict = "changes" if lo > 0 or hi < 0 else "no clear change (CI includes 0)"
        print(f"{'':13s} Trigram - transformer gap: before {gb:+.1%} {ci(gbs)}, after {ga:+.1%} {ci(gas)}, "
              f"change {ga - gb:+.1%} [{lo:+.1%}, {hi:+.1%}] -> {verdict}\n")
    print(f"Wrote {args.fig.with_suffix('.png').relative_to(ROOT)}, .svg and {args.csv.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
