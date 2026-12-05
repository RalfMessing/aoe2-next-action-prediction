"""Phase I, H3: is the models' confidence calibrated, and does that change around the age-up? (test split only)

Confidence = probability of the top-1 prediction (top5_probs[0]; tri_top5_probs[0] for the trigram), 10 equal-width
bins. ECE = sum over bins of (bin share) x |accuracy - mean confidence|, over all bins (bins with n < 30 are only
hidden in the plots); 95 % CIs from a bootstrap over sessions.

Groups (transformer only), using the command anchors of 21_ageup_view.py (first step whose true action is the age
research):
  before click  offsets -10..-1 of the Feudal or Castle command
  after click   Feudal +1..+10, Castle +1..+8
  rest          all other steps (including the click itself, offset 0)
A step that is both "after Feudal" and "before Castle" (fast Castle) counts as "after click"; the report gives n.

The trigram's top confidence bin is explained by refitting the trigram exactly as 11_predict.py does (training
split, collapsed sequences, min_count 1) and looking up how often each test context was seen in training; the refit
is checked against the stored tri_top5_probs.

Outputs  figures/phase1/h3_calibration.{png,svg}        full figure (supplement)
         figures/phase1/h3_calibration_slide.{png,svg}  16:9, 1920 x 1080 px, no text below 14 pt
         reports/h3_calibration.md
Usage    python scripts/25_calibration_view.py [--resamples 1000] [--seed 42]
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
PROCESSED = ROOT / "data" / "processed"
FIGDIR = ROOT / "figures" / "phase1"
REPORT = ROOT / "reports" / "h3_calibration.md"

N_BINS, MIN_N, CONFIDENT = 10, 30, 0.6
EDGES = np.linspace(0, 1, N_BINS + 1)
# age, true_token of the age research, "after" window; "before" is BEFORE for both
AGES = [("Feudal", 26, (1, 10)), ("Castle", 29, (1, 8))]
BEFORE = (-10, -1)
GROUPS = ["before click", "after click", "rest"]
TITLE_NEUTRAL = "Calibration of the top-1 confidence: overall and around the age-up click"
TOP_BIN = 0.9        # trigram top bin analysed in the report
RARE_MAX = 2         # "rare" context = seen at most this often in training
MIN_PT = 14

# Same roles as 21/23: transformer blue, trigram orange. Groups (transformer only) use other hues so they are not
# read as models; aqua/violet/dark neutral pass the all-pairs CVD and contrast checks, markers add a second cue.
C_TF, C_TRI = "#257de0", "#f47230"
C_GROUP = {"before click": "#00a888", "after click": "#6a4ce2", "rest": "#333333"}
M_GROUP = {"before click": "s", "after click": "D", "rest": "o"}
INK, INK_2, GRID = "#191919", "#555555", "#e6e6e6"


# ---------------------------------------------------------------------------------------------- data
def load(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df[df["split"] == "test"].sort_values(["session_id", "step"]).reset_index(drop=True)
    df["conf_tf"] = df["top5_probs"].map(lambda p: float(p[0]))
    df["conf_tri"] = df["tri_top5_probs"].map(lambda p: float(p[0]))
    before = pd.Series(False, index=df.index)
    after = pd.Series(False, index=df.index)
    for _, token, (lo, hi) in AGES:
        cmd = df[df["true_token"] == token].groupby("session_id")["step"].min()
        off = df["step"] - df["session_id"].map(cmd)  # NaN for sessions without the command
        before |= off.between(*BEFORE)
        after |= off.between(lo, hi)
    df["group"] = np.where(after, "after click", np.where(before, "before click", "rest"))
    df.attrs["overlap"] = int((before & after).sum())
    return df


def trigram_context_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Training count of the context at the backoff level the trigram used, per test step.

    Refits the trigram exactly as 11_predict.py (same sessions, training split, default min_count) and checks that
    its top-1 probability reproduces tri_top5_probs[0] on every step."""
    import aoe2_sequences as seqs  # scripts/ is on sys.path when this file is run as a script
    from aoe2_trigram import BOS_CONTEXT, TrigramModel

    _, sessions = seqs.prepare(PROCESSED)
    model = TrigramModel(len(seqs.load_vocab(PROCESSED))).fit([s.targets[:-1] for s in sessions["train"]])
    uni_total, uni_max = sum(model.unigram.values()), max(model.unigram.values())
    rows = []
    for s in sessions["test"]:
        seq = [int(t) for t in s.targets[:-1]]
        hist = [BOS_CONTEXT, BOS_CONTEXT] + seq
        for i in range(len(seq)):
            p2, p1 = hist[i], hist[i + 1]
            tri, bi = model.trigram.get((p2, p1)), model.bigram.get(p1)
            rows.append((s.session_id, i, p2, p1, sum(tri.values()) if tri else 0, max(tri.values()) if tri else 0,
                         sum(bi.values()) if bi else 0, max(bi.values()) if bi else 0))
    c = pd.DataFrame(rows, columns=["session_id", "step", "prev2", "prev1", "tri_total", "tri_max", "bi_total",
                                    "bi_max"])
    d = df[["session_id", "step", "tri_level", "conf_tri", "tri_is_top1"]].merge(
        c, on=["session_id", "step"], how="left", validate="one_to_one")
    level = d["tri_level"]
    d["ctx_count"] = np.select([level.eq("trigram"), level.eq("bigram")], [d["tri_total"], d["bi_total"]], uni_total)
    top = np.select([level.eq("trigram"), level.eq("bigram")], [d["tri_max"], d["bi_max"]], uni_max)
    assert np.allclose(top / d["ctx_count"], d["conf_tri"]), "trigram refit does not reproduce tri_top5_probs"
    return d


def trigram_top_bin(ctx: pd.DataFrame, vocab_names: dict) -> dict:
    top = ctx[ctx["conf_tri"] >= TOP_BIN].copy()
    buckets = pd.cut(top["ctx_count"], [0, 1, 2, 5, 20, np.inf], labels=["1", "2", "3-5", "6-20", ">20"])
    by_count = top.groupby(buckets, observed=False)["tri_is_top1"].agg(["size", "mean"])
    names = {**vocab_names, -1: "(session start)"}
    contexts = (top.groupby(["tri_level", "prev2", "prev1"])
                .agg(n=("step", "size"), count=("ctx_count", "first"), acc=("tri_is_top1", "mean"))
                .sort_values("n", ascending=False).head(8).reset_index())
    contexts["context"] = [f"{names[a]} › {names[b]}" if lv == "trigram" else f"{names[b]} (bigram)"
                           for lv, a, b in zip(contexts["tri_level"], contexts["prev2"], contexts["prev1"])]
    rare = top["ctx_count"] <= RARE_MAX
    return {"n": len(top), "acc": top["tri_is_top1"].mean(), "levels": top["tri_level"].value_counts(),
            "by_count": by_count, "contexts": contexts, "n_rare": int(rare.sum()),
            "acc_rare": top.loc[rare, "tri_is_top1"].mean(), "acc_common": top.loc[~rare, "tri_is_top1"].mean(),
            "n_p1": int((top["conf_tri"] >= 1 - 1e-9).sum()), "confirmed": rare.mean() > 0.5}


def bin_index(conf: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(conf, EDGES[1:-1]), 0, N_BINS - 1)


class Calib:
    """Per-bin statistics, ECE and a session bootstrap for one (confidence, hit) set of steps."""

    def __init__(self, sessions: np.ndarray, conf: np.ndarray, hit: np.ndarray):
        b = bin_index(conf)
        sid, inv = np.unique(sessions, return_inverse=True)
        shape = (len(sid), N_BINS)
        self.cnt, self.sconf, self.shit = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        np.add.at(self.cnt, (inv, b), 1)
        np.add.at(self.sconf, (inv, b), conf)
        np.add.at(self.shit, (inv, b), hit.astype(float))
        self.n_sessions, self.n = len(sid), len(conf)
        self.mean_conf, self.acc = float(conf.mean()), float(hit.mean())

    @staticmethod
    def _ece(cnt, sconf, shit):
        n = cnt.sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            gap = np.abs(shit - sconf) / n[..., None]  # per bin: |sum hit - sum conf| / N = share x |acc - conf|
        return np.nansum(gap, -1)

    def table(self) -> pd.DataFrame:
        n = self.cnt.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return pd.DataFrame({"lo": EDGES[:-1], "hi": EDGES[1:], "n": n.astype(int),
                                 "conf": self.sconf.sum(0) / n, "acc": self.shit.sum(0) / n})

    def ece(self) -> float:
        return float(self._ece(self.cnt.sum(0), self.sconf.sum(0), self.shit.sum(0)))

    def boot(self, resamples: int, seed: int) -> tuple[float, float]:
        idx = np.random.default_rng(seed).integers(0, self.n_sessions, size=(resamples, self.n_sessions))
        e = self._ece(self.cnt[idx].sum(1), self.sconf[idx].sum(1), self.shit[idx].sum(1))
        lo, hi = np.percentile(e, [2.5, 97.5])
        return float(lo), float(hi)


# ---------------------------------------------------------------------------------------------- plotting
def reliability(ax, axn, series: list[tuple[str, pd.DataFrame, str, str, str]], fs: dict, counts_as_share: bool):
    """series: (label, bin table, colour, marker, shown in the lower strip). Bins with n < MIN_N are hidden."""
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(0.015, 0.045, "perfect calibration", rotation=45, rotation_mode="anchor", ha="left", va="bottom",
            fontsize=fs["note"], color=INK_2, transform=ax.transData)
    in_strip = [x for x in series if x[4]]
    width = 0.1 / (len(in_strip) + 1)
    for label, t, color, marker, _ in series:
        shown = t[t["n"] >= MIN_N]
        ax.plot(shown["conf"], shown["acc"], color=color, lw=fs["lw"], marker=marker, ms=fs["ms"], mec="white",
                mew=1.2, label=label, zorder=3)
    for i, (_, t, color, _, _) in enumerate(in_strip):
        h = t["n"] / t["n"].sum() if counts_as_share else t["n"]
        axn.bar(t["lo"] + width * (i + 1), h.where(t["n"] >= MIN_N, 0), width=width * 0.9, color=color, lw=0)
    for a in (ax, axn):
        a.set_xlim(0, 1)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.tick_params(length=0, labelsize=fs["tick"])
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal", adjustable="box") if fs.get("square") else None
    ax.tick_params(labelbottom=False)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axn.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    if counts_as_share:
        axn.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axn.set_xlabel("Confidence (top-1 probability)", fontsize=fs["label"])
    axn.set_ylabel("share" if counts_as_share else "steps", fontsize=fs["small_label"])
    axn.locator_params(axis="y", nbins=2)


def figure(stats: dict, slide: bool, title: str, out: Path) -> float:
    fs = ({"title": 24, "panel": 19, "tick": 15, "label": 16, "small_label": 14, "legend": 15, "note": 14,
           "foot": 14, "lw": 2.6, "ms": 9} if slide else
          {"title": 12, "panel": 10.5, "tick": 8.5, "label": 9, "small_label": 8, "legend": 8.5, "note": 8,
           "foot": 7.5, "lw": 1.8, "ms": 5})
    plt.rcParams.update({"font.size": fs["tick"], "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_2,
                         "ytick.color": INK_2, "axes.edgecolor": INK_2, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(16, 9) if slide else (11, 5.6), dpi=120 if slide else 100, facecolor="white")
    if slide:
        outer = fig.add_gridspec(1, 2, wspace=0.2, left=0.075, right=0.975, top=0.8, bottom=0.235)
        cells = [outer[0, 0].subgridspec(2, 1, height_ratios=[4, 1], hspace=0.07),
                 outer[0, 1].subgridspec(2, 1, height_ratios=[6, 4], hspace=0.07)]  # right strip ~40 %
        cells = [(c[0], c[1]) for c in cells]
    else:  # full figure: unchanged layout
        gs = fig.add_gridspec(2, 2, height_ratios=[4, 1], hspace=0.07, wspace=0.18)
        cells = [(gs[0, 0], gs[1, 0]), (gs[0, 1], gs[1, 1])]
    m = stats["models"]
    g = stats["groups"]

    def ece_txt(s):
        return f"ECE {s['ece']:.3f} [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}]"

    panels = [
        ("All test steps: transformer vs. trigram",
         [(f"Transformer  ({ece_txt(m['Transformer'])})", m["Transformer"]["table"], C_TF, "o", True),
          (f"Trigram  ({ece_txt(m['Trigram'])})", m["Trigram"]["table"], C_TRI, "o", True)], False),
        ("Transformer around the age-up click",
         [(f"{k}  ({ece_txt(g[k])})", g[k]["table"], C_GROUP[k], M_GROUP[k], not (slide and k == "rest"))
          for k in GROUPS], True),
    ]
    axes = []
    for j, (ptitle, series, share) in enumerate(panels):
        ax = fig.add_subplot(cells[j][0])
        axn = fig.add_subplot(cells[j][1], sharex=ax)
        axes.append((ax, axn))
        reliability(ax, axn, series, fs, share)
        ax.set_title(ptitle, loc="left", fontsize=fs["panel"], pad=8)
        if j == 0:
            ax.set_ylabel("Accuracy (top-1 hit rate)", fontsize=fs["label"])
        ax.legend(loc="upper left", frameon=False, fontsize=fs["legend"], handlelength=1.6)
    if slide:
        slide_annotations(axes, stats, fs)
    nt = stats["n_steps"]
    gn = ", ".join(f"{k} {g[k]['n']:,}" for k in GROUPS)
    foot = (f"Test split, {nt:,} steps in {stats['n_sessions']} sessions (groups: {gn}). Confidence = top-1 probability, "
            f"10 equal-width bins;\nbins with n < {MIN_N} hidden. ECE over all bins with 95 % CI from a bootstrap over "
            f"sessions ({stats['resamples']:,} resamples). Groups: offsets {BEFORE[0]}..{BEFORE[1]} before and\n"
            f"Feudal +1..+10 / Castle +1..+8 after the first age-up command; rest = all other steps. Strips: steps per bin "
            f"(left), group share (right)." if slide else
            f"Test split, {nt:,} steps in {stats['n_sessions']} sessions (groups: {gn}). Confidence = top-1 probability, "
            f"10 equal-width bins, bins with n < {MIN_N} hidden.\nECE over all bins; 95 % CI from a bootstrap over sessions "
            f"({stats['resamples']:,} resamples). Groups: offsets {BEFORE[0]}..{BEFORE[1]} before / Feudal +1..+10, "
            f"Castle +1..+8 after the first age-up command; rest = all other steps.\nLower strips: steps per bin (left), "
            f"share of the group's steps per bin (right).")
    if slide:
        fig.suptitle(title, x=0.075, y=0.975, ha="left", va="top", fontsize=fs["title"], fontweight="bold",
                     linespacing=1.25)
        fig.text(0.07, 0.015, foot, fontsize=fs["foot"], color=INK_2, va="bottom", linespacing=1.35)
    else:
        fig.suptitle(title, x=0.07, y=0.99, ha="left", fontsize=fs["title"], fontweight="bold")
        fig.text(0.07, 0.0, foot, fontsize=fs["foot"], color=INK_2, va="top", linespacing=1.35)
    fig.canvas.draw()
    sizes = [t.get_fontsize() for t in fig.findobj(plt.Text) if t.get_text().strip() and t.get_visible()]
    if slide:
        assert min(sizes) >= MIN_PT, f"slide text below {MIN_PT} pt: {min(sizes)}"
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        kw = {"dpi": 120, "facecolor": "white"} if slide else {"dpi": 200, "bbox_inches": "tight", "facecolor": "white"}
        fig.savefig(out.with_suffix(f".{ext}"), **kw)
    plt.close(fig)
    return min(sizes)


def slide_annotations(axes, stats: dict, fs: dict) -> None:
    (ax_l, _), (_, strip_r) = axes
    tb = stats["tri_top"]
    if tb["confirmed"]:  # label the trigram's top-bin point only if the rare-context explanation holds
        t = stats["models"]["Trigram"]["table"].iloc[-1]
        ax_l.annotate(f"contexts seen once or twice\nin training → p = 1.0", xy=(t["conf"], t["acc"]),
                      xytext=(0.97, 0.2), ha="right", va="center", fontsize=fs["note"] + 1, color=INK,
                      linespacing=1.3, arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 1.2, "shrinkB": 8})
    ce = stats["confident"]
    ymax = max(p.get_height() for p in strip_r.patches)  # bars only: computed before the shaded span is added
    strip_r.axvspan(CONFIDENT, 1, color="#f2f2f2", lw=0, zorder=0)
    strip_r.set_ylim(0, ymax * 1.5)
    strip_r.text(0.99, 0.96, f"confidence ≥ {CONFIDENT}: {ce['before click']['share_conf']:.0%} of steps before "
                 f"→ {ce['after click']['share_conf']:.0%} after", transform=strip_r.transAxes, ha="right", va="top",
                 fontsize=fs["note"] + 1, color=INK)
    strip_r.locator_params(axis="y", nbins=3)


def slide_title(stats: dict) -> str:
    b, a = stats["groups"]["before click"], stats["groups"]["after click"]
    dc, da = (a["conf"] - b["conf"]) * 100, (a["acc"] - b["acc"]) * 100
    return ("The transformer knows when it is unsure: after the age-up click\nits confidence falls as much as its "
            f"accuracy ({dc:.0f} vs. {da:.0f} pp)").replace("(-", "(\u2212").replace("vs. -", "vs. \u2212")


# ---------------------------------------------------------------------------------------------- report
def bins_md(t: pd.DataFrame) -> list[str]:
    out = ["| Bin | n | Mean confidence | Accuracy | Gap (conf − acc) |", "|---|---|---|---|---|"]
    for r in t.itertuples():
        hidden = " (hidden)" if r.n < MIN_N else ""
        if r.n == 0:
            out.append(f"| {r.lo:.1f}-{r.hi:.1f} | 0 | - | - | - |")
        else:
            out.append(f"| {r.lo:.1f}-{r.hi:.1f}{hidden} | {r.n:,} | {r.conf:.3f} | {r.acc:.3f} | "
                       f"{(r.conf - r.acc) * 100:+.1f} pp |")
    return out


def confident_errors(df: pd.DataFrame) -> dict:
    out = {}
    for k in GROUPS:
        d = df[df["group"] == k]
        conf = d[d["conf_tf"] >= CONFIDENT]
        wrong = conf[~conf["is_top1"]]
        pairs = (wrong["true_object"] + " -> " + wrong["top1_object"]).value_counts().head(5)
        out[k] = {"n": len(d), "n_conf": len(conf), "n_wrong": len(wrong), "pairs": pairs,
                  "share_conf": len(conf) / max(len(d), 1)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, default=PROCESSED / "predictions.parquet")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load(args.predictions)
    stats = {"n_steps": len(df), "n_sessions": df["session_id"].nunique(), "resamples": args.resamples,
             "models": {}, "groups": {}}
    for i, (name, conf, hit) in enumerate((("Transformer", "conf_tf", "is_top1"), ("Trigram", "conf_tri", "tri_is_top1"))):
        c = Calib(df["session_id"].to_numpy(), df[conf].to_numpy(), df[hit].to_numpy())
        stats["models"][name] = {"table": c.table(), "ece": c.ece(), "ci": c.boot(args.resamples, args.seed + i),
                                 "n": c.n, "conf": c.mean_conf, "acc": c.acc}
    for i, k in enumerate(GROUPS):
        d = df[df["group"] == k]
        c = Calib(d["session_id"].to_numpy(), d["conf_tf"].to_numpy(), d["is_top1"].to_numpy())
        stats["groups"][k] = {"table": c.table(), "ece": c.ece(), "ci": c.boot(args.resamples, args.seed + 10 + i),
                              "n": c.n, "sessions": c.n_sessions, "conf": c.mean_conf, "acc": c.acc}
    ce = confident_errors(df)
    stats["confident"] = ce
    vocab_names = pd.read_csv(PROCESSED / "vocab.csv").set_index("token_id")["name"].to_dict()
    tb = trigram_top_bin(trigram_context_counts(df), vocab_names)
    stats["tri_top"] = tb

    figure(stats, slide=False, title=TITLE_NEUTRAL, out=FIGDIR / "h3_calibration")
    title = slide_title(stats)
    min_pt = figure(stats, slide=True, title=title, out=FIGDIR / "h3_calibration_slide")

    m, g = stats["models"], stats["groups"]
    out = ["# H3: calibration of the top-1 confidence (test split)", "",
           f"Generated by `scripts/25_calibration_view.py`. {stats['n_steps']:,} steps in {stats['n_sessions']} "
           f"sessions. Confidence = top-1 probability (`top5_probs[0]`, trigram `tri_top5_probs[0]`), "
           f"{N_BINS} equal-width bins. ECE = Σ (bin share) × |accuracy − mean confidence| over all bins; 95 % CI "
           f"from a bootstrap over sessions ({args.resamples:,} resamples, seed {args.seed}). Bins with n < {MIN_N} "
           f"are hidden in the figures but count in the ECE.", "",
           "![full](../figures/phase1/h3_calibration.png)", "",
           "## Overall", "", "| Model | n steps | Mean confidence | Accuracy | ECE [95 % CI] |", "|---|---|---|---|---|"]
    for name, s in m.items():
        out.append(f"| {name} | {s['n']:,} | {s['conf']:.3f} | {s['acc']:.3f} | {s['ece']:.3f} "
                   f"[{s['ci'][0]:.3f}, {s['ci'][1]:.3f}] |")
    for name, s in m.items():
        out += ["", f"{name}, per bin:", ""] + bins_md(s["table"])

    tb = stats["tri_top"]
    lv = ", ".join(f"{k} {v}" for k, v in tb["levels"].items())
    out += ["", f"## Why the trigram's top bin ({TOP_BIN}-1.0) is wrong so often", "",
            f"{tb['n']} steps, accuracy {tb['acc']:.1%}; backoff level used: {lv}; {tb['n_p1']} of them have "
            f"p = 1.0. Context count = how often the context of the level used occurred in training (trigram: "
            f"the two previous actions; refit of the trigram, reproduces `tri_top5_probs` on all steps).", "",
            "| Context seen in training | Steps | Share | Accuracy |", "|---|---|---|---|"]
    for k, r in tb["by_count"].iterrows():
        acc = f"{r['mean']:.1%}" if r["size"] else "-"
        out.append(f"| {k} × | {int(r['size'])} | {r['size'] / tb['n']:.1%} | {acc} |")
    out += ["", "Most frequent contexts in this bin:", "", "| Context | Steps | Seen in training | Accuracy |",
            "|---|---|---|---|"]
    for r in tb["contexts"].itertuples():
        out.append(f"| {r.context} | {r.n} | {int(r.count)} × | {r.acc:.0%} |")
    rare_txt = (f"{tb['n_rare']} of the {tb['n']} steps ({tb['n_rare'] / tb['n']:.0%}) use a context seen at most "
                f"{RARE_MAX} times in training, and these are right only {tb['acc_rare']:.0%} of the time; the "
                f"other {tb['n'] - tb['n_rare']} steps are right {tb['acc_common']:.0%} of the time.")
    if tb["confirmed"]:
        out += ["", f"**Explanation:** most of the bin are rare contexts. {rare_txt} With one or two training "
                f"examples the maximum-likelihood trigram puts all its mass on the action it saw (p = 1.0), so its "
                f"'certainty' is an artefact of sparse counts, not knowledge. The well-predicted rest is mainly the "
                f"session start, which is common and nearly deterministic."]
    else:
        out += ["", f"**Rare contexts do not explain most of the bin.** {rare_txt} See the context table above "
                f"for what dominates instead."]

    out += ["", "## Transformer around the age-up click", "",
            f"Groups from the first Feudal / Castle research command (as in `21_ageup_view.py`): before = offsets "
            f"{BEFORE[0]}..{BEFORE[1]}, after = Feudal +1..+10 or Castle +1..+8, rest = all other steps (including "
            f"the click itself). {df.attrs['overlap']} steps are both after Feudal and before Castle (fast Castle) "
            f"and count as *after click*.", "",
            "| Group | n steps | Sessions | Mean confidence | Accuracy | Conf − acc | ECE [95 % CI] |",
            "|---|---|---|---|---|---|---|"]
    for k in GROUPS:
        s = g[k]
        out.append(f"| {k} | {s['n']:,} | {s['sessions']} | {s['conf']:.3f} | {s['acc']:.3f} | "
                   f"{(s['conf'] - s['acc']) * 100:+.1f} pp | {s['ece']:.3f} [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}] |")
    for k in GROUPS:
        out += ["", f"*{k}*, per bin:", ""] + bins_md(g[k]["table"])

    out += ["", f"## Confident errors (transformer, confidence ≥ {CONFIDENT})", "",
            "| Group | Steps | Confident steps | Confident and wrong | Most common (true -> predicted), n |",
            "|---|---|---|---|---|"]
    for k in GROUPS:
        c = ce[k]
        pairs = "; ".join(f"{p} ({v})" for p, v in c["pairs"].items()) or "-"
        share = f"{c['n_wrong'] / c['n_conf']:.1%} ({c['n_wrong']}/{c['n_conf']})" if c["n_conf"] else "n/a (0/0)"
        out.append(f"| {k} | {c['n']:,} | {c['share_conf']:.1%} ({c['n_conf']}/{c['n']}) | {share} | {pairs} |")

    # findings (templated from the numbers above)
    tf, tri = m["Transformer"], m["Trigram"]
    b, a, r = g["before click"], g["after click"], g["rest"]

    def over(s):
        d = (s["conf"] - s["acc"]) * 100
        return f"{'over' if d > 0 else 'under'}confident by {abs(d):.1f} pp"

    def overlap(x, y):
        return not (x["ci"][1] < y["ci"][0] or y["ci"][1] < x["ci"][0])

    cb, ca = ce["before click"], ce["after click"]
    top_tri = tri["table"].iloc[-1]
    fnd = [
        f"Overall both models are {'similarly' if overlap(tf, tri) else ('better' if tf['ece'] < tri['ece'] else 'worse')} "
        f"calibrated (ECE transformer {tf['ece']:.3f} [{tf['ci'][0]:.3f}, {tf['ci'][1]:.3f}], trigram {tri['ece']:.3f} "
        f"[{tri['ci'][0]:.3f}, {tri['ci'][1]:.3f}], n = {tf['n']:,} steps{', CIs overlap' if overlap(tf, tri) else ''}); "
        f"both are slightly overconfident on average (transformer {over(tf)}, trigram {over(tri)}).",
        f"The trigram's top bin is badly overconfident: at confidence {top_tri['lo']:.1f}-{top_tri['hi']:.1f} "
        f"(mean {top_tri['conf']:.2f}, n = {int(top_tri['n'])}) it is right only {top_tri['acc']:.0%} of the time, "
        f"while the transformer's top bin is right {tf['table'].iloc[-1]['acc']:.0%} "
        f"(n = {int(tf['table'].iloc[-1]['n'])}); the transformer's largest gaps are in the middle-high bins "
        f"(0.6-0.9: +{(tf['table'].iloc[6:9]['conf'] - tf['table'].iloc[6:9]['acc']).min() * 100:.0f} to "
        f"+{(tf['table'].iloc[6:9]['conf'] - tf['table'].iloc[6:9]['acc']).max() * 100:.0f} pp)"
        + (f"; {stats['tri_top']['n_rare']} of the trigram's {stats['tri_top']['n']} top-bin steps come from contexts "
           f"seen at most {RARE_MAX} times in training (accuracy {stats['tri_top']['acc_rare']:.0%})."
           if stats["tri_top"]["confirmed"] else "."),
        f"Around the age-up the transformer stays calibrated: its mean confidence drops by "
        f"{(b['conf'] - a['conf']) * 100:.0f} pp from before to after the click while its accuracy drops by "
        f"{(b['acc'] - a['acc']) * 100:.0f} pp ({over(b)} before, n = {b['n']:,}; {over(a)} after, n = {a['n']:,}).",
        f"ECE after the click is {a['ece']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] vs. {b['ece']:.3f} "
        f"[{b['ci'][0]:.3f}, {b['ci'][1]:.3f}] before and {r['ece']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] for the "
        f"rest (n = {r['n']:,}); the CIs {'overlap' if overlap(a, b) and overlap(a, r) else 'do not all overlap'}.",
        f"Confident predictions (≥ {CONFIDENT}) shrink from {cb['share_conf']:.0%} of the steps before the click to "
        f"{ca['share_conf']:.0%} after it and are wrong in {cb['n_wrong'] / max(cb['n_conf'], 1):.0%} "
        f"({cb['n_wrong']}/{cb['n_conf']}) vs. {ca['n_wrong'] / max(ca['n_conf'], 1):.0%} "
        f"({ca['n_wrong']}/{ca['n_conf']}) of cases"
        + (f"; the most common confident errors after the click are "
           + ", ".join(f"{k} ({v})" for k, v in ca["pairs"].head(3).items()) + "."
           if len(ca["pairs"]) else "."),
    ]
    out += ["", "## Findings", ""] + [f"{i}. {s}" for i, s in enumerate(fnd, 1)]
    drop_c, drop_a = (b["conf"] - a["conf"]) * 100, (b["acc"] - a["acc"]) * 100
    out += ["", "## Slide", "", "![slide](../figures/phase1/h3_calibration_slide.png)", "",
            f"Title (chosen candidate A): \"{title.replace(chr(10), ' ')}\" (confidence {-drop_c:+.1f} pp, "
            f"accuracy {-drop_a:+.1f} pp, before vs. after the click). The full figure keeps the neutral title "
            f"\"{TITLE_NEUTRAL}\"."]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(out) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print(text)
    print(f"Slide: smallest text {min_pt:g} pt. Wrote {REPORT.relative_to(ROOT)}, "
          f"figures/phase1/h3_calibration(.png/.svg) and h3_calibration_slide(.png/.svg).")


if __name__ == "__main__":
    main()
