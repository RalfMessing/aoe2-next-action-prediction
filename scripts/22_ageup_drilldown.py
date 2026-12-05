"""Phase I, H2 drill-down: what goes wrong after the age-up command? (test split only)

Sessions are aligned on the age-up *command* as in 21_ageup_view.py (first step whose true action is
researching the age). The effect window (--window, offsets after the command) is compared with a control
window (--control, offsets before it):

  A) Which actions?  true action and transformer top-1 classified by the age the object needs relative to
     the new age (previous age / new age / later age / age-up tech) and by type (unit / building / tech);
     heatmap of (true class -> predicted class) for wrong predictions, control vs. window; the 10 true
     actions with the most errors in the window.
  B) For whom?       sessions split into terciles by the game time of the command; top-1 error per offset.
  C) How wrong?      rank bucket of the true action, plausibility of the top-1, top-1 probability.
  D) The click.      offset 0: p_true and rank for both models, what the transformer predicts instead,
                     hit rate per tercile.

Required age per object: from civilization_object for the session's civ if it is narrowed to one civ; otherwise
the most common required age among the session's candidate civs (ties -> earlier age). The plain "earliest over
all civs" (game_object.required_age) is not used: single civ rules such as the Dark Age Spearman (Armenians) or
the Dark Age eco techs (Burgundians) would then put Spearman or Double-Bit Axe into the Dark Age for every
session that is not narrowed to one civ. The report counts how many steps that rule would classify differently.

Outputs  figures/phase1/h2_drill_<age>_{A_confusion,B_terciles,C_confidence}.{png,svg}
         reports/h2_drilldown_<age>.md
Usage    python scripts/22_ageup_drilldown.py --age Feudal --window 1 10 --control -10 -1
"""
from __future__ import annotations

import argparse
import re
import sqlite3
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator, PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
AGE_CODE = {"Feudal": 2, "Castle": 3, "Imperial": 4}
AGE_NAMES = {1: "Dark", 2: "Feudal", 3: "Castle", 4: "Imperial"}
TYPE_LABEL = {"UNIT": "unit", "BUILDING": "building", "TECHNOLOGY": "tech"}
AGE_CLASSES = ["previous age", "new age", "later age"]
CLASS_ORDER = [f"{a} · {t}" for a in AGE_CLASSES for t in ("unit", "building", "tech")] + ["age-up tech"]
TERCILES = ["early", "medium", "late"]

# Inks and colours (same roles as 21_ageup_view.py): window = categorical slot 1, control = neutral gray;
# terciles are ordered, so they get one hue light -> dark.
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
C_WINDOW, C_CONTROL = "#257de0", "#9c9c9c"
C_TERCILE = {"early": "#8fb8ee", "medium": "#3f86e0", "late": "#12437f"}


# ---------------------------------------------------------------------------------------------- helpers
def pct(k: float, n: int, digits: int = 1) -> str:
    return f"{k / n:.{digits}%} ({int(k)}/{n})" if n else "n/a (0/0)"


def md_table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def quartiles(x: pd.Series) -> str:
    if x.empty:
        return "n/a (n = 0)"
    q1, q2, q3 = x.quantile([0.25, 0.5, 0.75])
    return f"{q2:.2f} [{q1:.2f}, {q3:.2f}] (n = {len(x)})"


def reason_codes(reasons: pd.Series) -> tuple[Counter, Counter]:
    """Counts of reason codes and of reason texts (numbers in spending details replaced by N)."""
    codes, texts = Counter(), Counter()
    for rs in reasons:
        for r in filter(None, (p.strip() for p in re.split(r";\s*", rs))):
            codes[r.split(":")[0]] += 1
            texts[re.sub(r"\d{3,}", "N", r)] += 1
    return codes, texts


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, path: Path) -> list[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return [str(path.with_suffix(".png").relative_to(ROOT))]


# ---------------------------------------------------------------------------------------------- data
def load(args) -> tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(args.predictions)
    df = df[df["split"] == "test"].sort_values(["session_id", "step"]).reset_index(drop=True)
    vocab = pd.read_csv(args.vocab).set_index("token_id")
    age = AGE_CODE[args.age]
    age_tokens = set(vocab.index[vocab["name"].isin([f"{n} Age" for n in ("Feudal", "Castle", "Imperial")])
                                 & vocab["action"].eq("RESEARCH")])
    token = int(vocab.index[vocab["name"].eq(f"{args.age} Age") & vocab["action"].eq("RESEARCH")][0])

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    obj = pd.read_sql("SELECT id, type, required_age FROM game_object", con).set_index("id")
    civ_obj = {(c, o): a for c, o, a in con.execute("SELECT civ_id, object_id, required_age FROM civilization_object")}
    candidates: dict[int, list[int]] = {}
    for s, c in con.execute("""SELECT s.id, m.civ_id FROM session s JOIN civ_group_member m
                               ON m.group_id = s.civ_group_id"""):
        candidates.setdefault(s, []).append(c)
    con.close()

    gid = vocab["game_object_id"]
    n_differs = Counter()

    def needed_age(s: int, o: int) -> int:
        ages = Counter(civ_obj[c, o] for c in candidates.get(s, ()) if (c, o) in civ_obj)
        if not ages:
            return int(obj.at[o, "required_age"])
        return min(a for a, k in ages.items() if k == max(ages.values()))

    def classify(sessions: np.ndarray, tokens: np.ndarray) -> list[str]:
        out = []
        for s, t in zip(sessions, tokens):
            if t in age_tokens:
                out.append("age-up tech")
                continue
            o = int(gid[t])
            need = needed_age(s, o)
            n_differs[need != obj.at[o, "required_age"]] += 1
            rel = "previous age" if need < age else "new age" if need == age else "later age"
            out.append(f"{rel} · {TYPE_LABEL[obj.at[o, 'type']]}")
        return out

    # command anchor and offsets
    cmd = df[df["true_token"] == token].groupby("session_id")[["step", "start_time_s"]].min()
    d = df[df["session_id"].isin(cmd.index)].copy()
    d["offset"] = d["step"] - cmd.loc[d["session_id"], "step"].to_numpy()
    cmd["tercile"] = pd.qcut(cmd["start_time_s"], 3, labels=TERCILES)
    d["tercile"] = cmd.loc[d["session_id"], "tercile"].to_numpy()
    d["true_class"] = classify(d["session_id"].to_numpy(), d["true_token"].to_numpy())
    d["pred_class"] = classify(d["session_id"].to_numpy(), d["top1_token"].to_numpy())
    d["top1_p"] = d["top5_probs"].map(lambda p: float(p[0]))
    d["tri_top1_p"] = d["tri_top5_probs"].map(lambda p: float(p[0]))
    d["tri_rank"] = [list(t).index(y) + 1 if y in set(t) else 99 for t, y in zip(d["tri_top5_tokens"], d["true_token"])]
    d["tri_top1_object"] = vocab.loc[d["tri_top1_token"], "name"].to_numpy()
    differs_w = d.assign(flag=[needed_age(s, int(gid[t])) != obj.at[int(gid[t]), "required_age"]
                               if t not in age_tokens else False
                               for s, t in zip(d["session_id"], d["true_token"])])
    info = {"age": age, "token": token, "n_test_sessions": df["session_id"].nunique(), "cmd": cmd,
            "one_civ": sum(len(candidates.get(s, ())) == 1 for s in cmd.index), "differs": differs_w}
    return d, info


def window(d: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    return d[(d["offset"] >= lo) & (d["offset"] <= hi)]


# ---------------------------------------------------------------------------------------------- A
def part_a(d, W, C, args, figdir) -> tuple[list[str], dict]:
    out = ["## A) Which actions?", ""]
    rows = []
    for cls in CLASS_ORDER:
        r = []
        for part in (C, W):
            k = part["true_class"].eq(cls)
            r += [pct(k.sum(), len(part)), pct((~part.loc[k, "is_top1"]).sum(), int(k.sum()))]
        if any(not x.startswith("0.0%") and not x.startswith("n/a") for x in r[::2]):
            rows.append([cls] + r)
    out += ["True actions by class: share of all steps in the window, and the transformer's top-1 error on them.",
            ""] + md_table(["True class", "Control: share", "Control: error", "Window: share", "Window: error"],
                           rows)

    # heatmap of wrong predictions
    mats, ns = {}, {}
    for name, part in (("Control", C), ("Window", W)):
        wrong = part[~part["is_top1"]]
        ns[name] = len(wrong)
        mats[name] = pd.crosstab(wrong["true_class"], wrong["pred_class"]).reindex(
            index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0)
    used = [c for c in CLASS_ORDER if any(m.loc[c].sum() + m[c].sum() for m in mats.values())]
    shares = {k: m.loc[used, used] / max(ns[k], 1) for k, m in mats.items()}
    vmax = max(s.to_numpy().max() for s in shares.values())
    plt.rcParams.update({"font.size": 8.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_2,
                         "ytick.color": INK_2, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, gridspec_kw={"wspace": 0.04})
    for ax, (name, s) in zip(axes, shares.items()):
        lo, hi = (args.control if name == "Control" else args.window)
        im = ax.imshow(s.to_numpy(), cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(used)):
            for j in range(len(used)):
                v = s.iat[i, j]
                if v >= 0.005:
                    ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5,
                            color="white" if v > vmax * 0.55 else INK)
        ax.set_xticks(range(len(used)), used, rotation=40, ha="right")
        ax.set_yticks(range(len(used)), used)
        ax.set_xlabel("Transformer top-1 (predicted) class")
        ax.set_title(f"{name}: offsets {lo}..{hi}, n = {ns[name]} wrong predictions", loc="left", fontsize=9.5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("True class")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01, format=PercentFormatter(1.0, decimals=0))
    cb.outline.set_visible(False)
    cb.set_label("Share of the panel's wrong predictions")
    fig.suptitle(f"{args.age} Age: where do wrong predictions come from? (classes relative to {args.age} Age)",
                 x=0.07, ha="left", fontsize=11, fontweight="bold")
    figs = save(fig, figdir / f"h2_drill_{args.age.lower()}_A_confusion")
    out += ["", f"![A]({Path('..') / figs[0]})", "",
            f"Wrong transformer predictions as (true class -> predicted class), share of all wrong predictions "
            f"in the window (control n = {ns['Control']}, window n = {ns['Window']})."]

    # top confusions and top-10 true actions
    cells = {k: m.stack() for k, m in mats.items()}
    diff = (cells["Window"] / max(ns["Window"], 1) - cells["Control"] / max(ns["Control"], 1)).sort_values()
    top_w = cells["Window"].sort_values(ascending=False).head(3)
    out += ["", "Most common confusions in the window: " + "; ".join(
        f"{t} -> {p} {pct(v, ns['Window'])}" for (t, p), v in top_w.items()) + ".",
        f"Largest increase vs. control: {diff.index[-1][0]} -> {diff.index[-1][1]} ({diff.iloc[-1]:+.1%} points)."]

    wrong_w = W[~W["is_top1"]]
    rows = []
    for obj_name, g in wrong_w.groupby("true_object"):
        n_obj = int(W["true_object"].eq(obj_name).sum())
        instead = g["top1_object"].value_counts().head(3)
        c_err = int((~C.loc[C["true_object"].eq(obj_name), "is_top1"]).sum())
        c_n = int(C["true_object"].eq(obj_name).sum())
        rows.append((len(g), [obj_name, g["true_class"].iloc[0], pct(len(g), n_obj), pct(c_err, c_n),
                              ", ".join(f"{o} ({v})" for o, v in instead.items())]))
    rows = [r for _, r in sorted(rows, key=lambda x: -x[0])[:10]]
    out += ["", "The 10 true actions with the most transformer errors in the window (errors / occurrences):", ""]
    out += md_table(["True action", "Class", "Window: error", "Control: error", "Predicted instead (n)"], rows)
    fa = {"share_new_W": W["true_class"].str.startswith("new age").mean(),
          "share_new_C": C["true_class"].str.startswith("new age").mean(),
          "n_new_W": int(W["true_class"].str.startswith("new age").sum()), "nW": len(W), "nC": len(C),
          "n_new_C": int(C["true_class"].str.startswith("new age").sum()),
          "err_new_W": (~W.loc[W["true_class"].str.startswith("new age"), "is_top1"]),
          "top_conf": (top_w.index[0], top_w.iloc[0], ns["Window"]), "top_action": rows[0] if rows else None,
          "early_up": (int((C.loc[~C["is_top1"], "pred_class"] == "age-up tech").sum()), ns["Control"])}
    return out, fa


# ---------------------------------------------------------------------------------------------- B
def part_b(d, W, C, info, args, figdir) -> tuple[list[str], dict]:
    cmd = info["cmd"]
    bounds = cmd.groupby("tercile", observed=True)["start_time_s"].agg(["min", "max", "size"])
    lo, hi = min(args.control[0], args.window[0]), max(args.control[1], args.window[1])
    offs = np.arange(lo, hi + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, (col, label) in zip(axes, (("is_top1", "Transformer"), ("tri_is_top1", "Trigram"))):
        ax.axvspan(args.window[0] - 0.5, args.window[1] + 0.5, color="#f3f3f3", lw=0, zorder=0)
        ax.axvline(0, color=INK_2, lw=1)
        for t in TERCILES:
            s = d[d["tercile"].eq(t)]
            e = 1 - s.groupby("offset")[col].mean().reindex(offs)
            line = e.copy()
            line.loc[0] = np.nan
            b = bounds.loc[t]
            ax.plot(offs, line, color=C_TERCILE[t], lw=1.6, marker="o", ms=3,
                    label=f"{t}: {b['min'] / 60:.1f}-{b['max'] / 60:.1f} min, n = {b['size']} sessions")
            if 0 in e.index and not np.isnan(e.loc[0]):
                ax.plot([0], [e.loc[0]], "o", ms=7, color=C_TERCILE[t], mec="white", mew=1.5, clip_on=False)
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_ylim(0, 1.04)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        style(ax)
    axes[0].set_ylabel("Top-1 error rate")
    fig.supxlabel(f"Decisions relative to the {args.age} Age command (shaded: effect window; 0 = the click, "
                  f"drawn as a point)", fontsize=9, y=-0.03)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.06),
               title="Command time tercile", title_fontsize=8)
    fig.suptitle(f"{args.age} Age: top-1 error by command-time tercile (test split)", x=0.07, ha="left",
                 fontsize=11, fontweight="bold", y=1.0)
    figs = save(fig, figdir / f"h2_drill_{args.age.lower()}_B_terciles")

    rows, fb = [], {}
    for t in TERCILES:
        r = [t, f"{bounds.loc[t, 'min'] / 60:.1f}-{bounds.loc[t, 'max'] / 60:.1f} min", int(bounds.loc[t, "size"])]
        for col in ("is_top1", "tri_is_top1"):
            cc, ww = C[C["tercile"].eq(t)], W[W["tercile"].eq(t)]
            ec, ew = (~cc[col]).sum(), (~ww[col]).sum()
            r += [pct(ec, len(cc)), pct(ew, len(ww))]
            fb[t, col] = (ec / max(len(cc), 1), ew / max(len(ww), 1), len(cc), len(ww))
        rows.append(r)
    out = ["", "## B) For whom?", "", f"![B]({Path('..') / figs[0]})", "",
           "Top-1 error (errors / steps) per tercile of the command time:", ""]
    out += md_table(["Tercile", "Command time", "Sessions", "Transformer control", "Transformer window",
                     "Trigram control", "Trigram window"], rows)
    out += ["", "Per-offset points in the figure rest on one step per session, i.e. n ≤ the tercile's sessions."]
    return out, fb


# ---------------------------------------------------------------------------------------------- C
def part_c(W, C, args, figdir) -> tuple[list[str], dict]:
    out, fc = ["", "## C) How wrong?", ""], {}
    rows = []
    for name, part in (("Control", C), ("Window", W)):
        w = part[~part["is_top1"]]
        n = len(w)
        b = pd.cut(w["true_rank"], [1, 5, 20, np.inf], labels=["2-5", "6-20", ">20"])
        tw = part[~part["tri_is_top1"]]
        tri_near = int(tw["tri_rank"].le(5).sum())
        rows.append([name, n, pct((b == "2-5").sum(), n), pct((b == "6-20").sum(), n), pct((b == ">20").sum(), n),
                     len(tw), pct(tri_near, len(tw)), pct(len(tw) - tri_near, len(tw))])
        fc[name] = {"near": (b == "2-5").sum() / max(n, 1), "n": n, "p": w["top1_p"].median(),
                    "implaus": int((~w["top1_plausible"]).sum()), "tri_near": tri_near / max(len(tw), 1),
                    "tri_n": len(tw)}
    out += ["Rank of the true action among wrong predictions (transformer: full rank; trigram: only its top-5 "
            "is stored, so 2-5 vs. >5):", ""]
    out += md_table(["Window", "Transformer wrong", "rank 2-5", "rank 6-20", "rank >20", "Trigram wrong",
                     "rank 2-5", "rank >5"], rows)

    rows = []
    for name, part in (("Control", C), ("Window", W)):
        w = part[~part["is_top1"]]
        bad = w[~w["top1_plausible"]]
        codes, texts = reason_codes(bad["top1_reasons"])
        rows.append([name, pct(len(bad), len(w)), ", ".join(f"{c} {v}" for c, v in codes.most_common()) or "-",
                     "; ".join(f"{t} ({v})" for t, v in texts.most_common(3)) or "-"])
    out += ["", "Wrong transformer predictions whose top-1 fails the plausibility check (`top1_plausible` = False; "
            "reasons can co-occur). The trigram has no plausibility columns.", ""]
    out += md_table(["Window", "Implausible / wrong", "Reason codes (n)", "Most common reasons (n)"], rows)

    rows = []
    for name, part in (("Control", C), ("Window", W)):
        rows.append([name, quartiles(part.loc[~part["is_top1"], "top1_p"]),
                     quartiles(part.loc[part["is_top1"], "top1_p"]),
                     quartiles(part.loc[~part["tri_is_top1"], "tri_top1_p"])])
    out += ["", "Top-1 probability, median [IQR]:", ""]
    out += md_table(["Window", "Transformer, wrong", "Transformer, right", "Trigram, wrong"], rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, gridspec_kw={"wspace": 0.06})
    bins = np.linspace(0, 1, 21)
    for ax, (col, flag, label) in zip(axes, (("top1_p", "is_top1", "Transformer"),
                                             ("tri_top1_p", "tri_is_top1", "Trigram"))):
        for name, part, color in (("Control", C, C_CONTROL), ("Window", W, C_WINDOW)):
            x = part.loc[~part[flag], col]
            lo, hi = args.control if name == "Control" else args.window
            ax.hist(x, bins=bins, weights=np.full(len(x), 1 / max(len(x), 1)), histtype="step", lw=1.8,
                    color=color, label=f"{name} (offsets {lo}..{hi}), n = {len(x)} wrong")
        ax.set_title(f"{label}: top-1 probability of wrong predictions", loc="left", fontsize=10)
        ax.set_xlabel("Top-1 probability")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        style(ax)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Share of wrong predictions")
    fig.suptitle(f"{args.age} Age: confidence of wrong predictions", x=0.07, ha="left", fontsize=11,
                 fontweight="bold", y=1.03)
    figs = save(fig, figdir / f"h2_drill_{args.age.lower()}_C_confidence")
    out += ["", f"![C]({Path('..') / figs[0]})"]
    return out, fc


# ---------------------------------------------------------------------------------------------- D
def part_d(d, args) -> tuple[list[str], dict]:
    z = d[d["offset"].eq(0)]
    n = len(z)
    out = ["", "## D) The age-up action itself (offset 0)", "",
           f"n = {n} sessions (one click each)."]
    tf_b = pd.cut(z["true_rank"], [0, 1, 5, 20, np.inf], labels=["1", "2-5", "6-20", ">20"]).value_counts()
    tri_b = pd.cut(z["tri_rank"], [0, 1, 5, np.inf], labels=["1", "2-5", ">5"]).value_counts()
    out += [""] + md_table(
        ["Model", "p_true median [IQR]", "p_true mean", "rank 1", "rank 2-5", "rank 6-20", "rank >20 (trigram: >5)"],
        [["Transformer", quartiles(z["p_true"]), f"{z['p_true'].mean():.3f}", pct(tf_b["1"], n), pct(tf_b["2-5"], n),
          pct(tf_b["6-20"], n), pct(tf_b[">20"], n)],
         ["Trigram", quartiles(z["tri_p_true"]), f"{z['tri_p_true'].mean():.3f}", pct(tri_b["1"], n),
          pct(tri_b["2-5"], n), "-", pct(tri_b[">5"], n)]])
    miss = z[~z["is_top1"]]
    inst = miss["top1_object"].value_counts().head(5)
    tri_inst = z.loc[~z["tri_is_top1"], "tri_top1_object"].value_counts().head(5)
    out += ["", f"When the transformer misses the click (n = {len(miss)}), it predicts instead: "
            + ", ".join(f"{o} {pct(v, len(miss))}" for o, v in inst.items()) + ".",
            f"Trigram misses (n = {int((~z['tri_is_top1']).sum())}) predict: "
            + ", ".join(f"{o} ({v})" for o, v in tri_inst.items()) + "."]
    rows, fd = [], {"n": n, "tf": z["is_top1"].mean(), "tri": z["tri_is_top1"].mean(),
                    "tf_k": int(z["is_top1"].sum()), "tri_k": int(z["tri_is_top1"].sum()),
                    "instead": (inst.index[0], int(inst.iloc[0]), len(miss)) if len(inst) else None}
    for t in TERCILES:
        s = z[z["tercile"].eq(t)]
        rows.append([t, len(s), pct(s["is_top1"].sum(), len(s)), pct(s["tri_is_top1"].sum(), len(s))])
        fd[t] = (s["is_top1"].mean(), int(s["is_top1"].sum()), len(s))
    out += ["", "Hit rate of the click by command-time tercile:", ""]
    out += md_table(["Tercile", "Sessions", "Transformer top-1 hit", "Trigram top-1 hit"], rows)
    return out, fd


# ---------------------------------------------------------------------------------------------- findings
def findings(args, W, C, fa, fb, fc, fd) -> list[str]:
    f = []
    errW, errC = 1 - W["is_top1"].mean(), 1 - C["is_top1"].mean()
    (tc, pc), v, nw = fa["top_conf"]
    f.append(f"A: New-{args.age}-Age actions make up {fa['share_new_W']:.0%} of the window steps "
             f"({fa['n_new_W']}/{fa['nW']}) vs. {fa['share_new_C']:.0%} in control ({fa['n_new_C']}/{fa['nC']}), "
             f"and the transformer's top-1 error rises from {errC:.0%} (n = {len(C)}) to {errW:.0%} (n = {len(W)}); "
             f"the most common confusion in the window is {tc} -> {pc} ({v}/{nw} wrong predictions).")
    rise = {t: fb[t, "is_top1"][1] - fb[t, "is_top1"][0] for t in TERCILES}
    big = max(rise, key=rise.get)
    c0, w0, nc, nw2 = fb[big, "is_top1"]
    f.append(f"B: The rise in transformer error is largest for {big} age-ups ({c0:.0%} -> {w0:.0%}, "
             f"n = {nc} / {nw2} steps; the other terciles: "
             + ", ".join(f"{t} {rise[t]:+.0%}" for t in TERCILES if t != big) + ").")
    cC, cW = fc["Control"], fc["Window"]
    more = "more" if cW["near"] > cC["near"] else "less"
    f.append(f"C: Window errors are {more} often near misses than control errors (true action at rank 2-5: "
             f"{cW['near']:.0%} of n = {cW['n']} vs. {cC['near']:.0%} of n = {cC['n']}), with median top-1 probability "
             f"{cW['p']:.2f} vs. {cC['p']:.2f}, and only {cW['implaus']} of the {cW['n']} wrong window predictions "
             f"fail the plausibility check.")
    k, n = fa["early_up"]
    f.append(f"A/D: Before the click the transformer anticipates it: {pct(k, n)} of its wrong control predictions "
             f"are an age-up tech, i.e. it often expects the age-up a few decisions too early.")
    best = max(TERCILES, key=lambda t: fd[t][0])
    inst = f"; its most common miss is {fd['instead'][0]} ({fd['instead'][1]}/{fd['instead'][2]})" if fd["instead"] else ""
    f.append(f"D: The click itself is hit by the transformer in {fd['tf']:.0%} of sessions ({fd['tf_k']}/{fd['n']}) "
             f"vs. {fd['tri']:.0%} for the trigram ({fd['tri_k']}/{fd['n']}), best for {best} age-ups "
             f"({fd[best][1]}/{fd[best][2]}){inst}.")
    return ["", "## Findings", ""] + [f"{i}. {s}" for i, s in enumerate(f, 1)]


# ---------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--age", required=True, choices=list(AGE_CODE))
    ap.add_argument("--window", type=int, nargs=2, metavar=("START", "END"), default=[1, 10])
    ap.add_argument("--control", type=int, nargs=2, metavar=("START", "END"), default=[-10, -1])
    ap.add_argument("--predictions", type=Path, default=PROCESSED / "predictions.parquet")
    ap.add_argument("--vocab", type=Path, default=PROCESSED / "vocab.csv")
    ap.add_argument("--db", type=Path, default=PROCESSED / "aoe2.db")
    ap.add_argument("--figdir", type=Path, default=ROOT / "figures" / "phase1")
    ap.add_argument("--reportdir", type=Path, default=ROOT / "reports")
    args = ap.parse_args()

    d, info = load(args)
    W, C = window(d, *args.window), window(d, *args.control)
    n_cmd = len(info["cmd"])
    head = [f"# H2 drill-down: {args.age} Age (test split)", "",
            f"Generated by `scripts/22_ageup_drilldown.py --age {args.age} --window {args.window[0]} {args.window[1]} "
            f"--control {args.control[0]} {args.control[1]}`. Sessions aligned on the first `{args.age} Age` "
            f"research command (token {info['token']}): {n_cmd} of {info['n_test_sessions']} test sessions "
            f"({info['n_test_sessions'] - n_cmd} without command skipped). Required ages: per civ for "
            f"{info['one_civ']} of the {n_cmd} sessions (narrowed to one civ), else the most common age among the "
            f"session's candidate civs. The earliest age over all civs would differ for "
            f"{pct(int(info['differs'].loc[info['differs']['offset'].between(*args.window), 'flag'].sum()), len(W))} "
            f"window steps and {pct(int(info['differs'].loc[info['differs']['offset'].between(*args.control), 'flag'].sum()), len(C))} "
            f"control steps (true actions; mostly single-civ rules such as the Armenian Dark Age Spearman).",
            "",
            f"Effect window: offsets {args.window[0]}..{args.window[1]}, n = {len(W)} steps in "
            f"{W['session_id'].nunique()} sessions; control: offsets {args.control[0]}..{args.control[1]}, "
            f"n = {len(C)} steps in {C['session_id'].nunique()} sessions. Top-1 error: transformer "
            f"{pct((~C['is_top1']).sum(), len(C))} -> {pct((~W['is_top1']).sum(), len(W))}, trigram "
            f"{pct((~C['tri_is_top1']).sum(), len(C))} -> {pct((~W['tri_is_top1']).sum(), len(W))}.", ""]
    a, fa = part_a(d, W, C, args, args.figdir)
    b, fb = part_b(d, W, C, info, args, args.figdir)
    c, fc = part_c(W, C, args, args.figdir)
    dd, fd = part_d(d, args)
    report = "\n".join(head + a + b + c + dd + findings(args, W, C, fa, fb, fc, fd)) + "\n"
    path = args.reportdir / f"h2_drilldown_{args.age.lower()}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {path.relative_to(ROOT)} and figures/phase1/h2_drill_{args.age.lower()}_*.png/.svg")


if __name__ == "__main__":
    main()
