#!/usr/bin/env python3
"""Phase II, probing: is the current age linearly readable from the hidden states?

Label: age_prev (1 Dark, 2 Feudal, 3 Castle, 4 Imperial), the age at the last step the model has seen.
`age` (the predicted step) is reported once as a check. Inputs: data/internals/hidden.npz and index.parquet
(see scripts/30_extract_internals.py), data/processed/predictions.parquet for the Phase I link.

Method
  Per layer 0-4: StandardScaler fit on val, multinomial logistic regression (lbfgs, C = 1,
  class_weight="balanced") trained on val, evaluated on test. Metric: balanced accuracy, 95 % CI from a
  bootstrap over test sessions (1,000 resamples, seed 42; the same resamples for every method, so
  differences get a CI too). The best layer is chosen by 5-fold session-grouped CV on val, not on test.
  Clock baseline: for each minute_prev (the clock the model has seen), the most common age_prev in val;
  minutes not seen in val take the value of the nearest earlier minute. Majority baseline: the most common
  age_prev in val.
  Feudal alignment: anchor = first step whose true action is the Feudal Age research command (token 26),
  test split, exactly as scripts/21_ageup_view.py. Per offset -10..+30: share of sessions classified
  "Feudal or later" (age >= 2) by the label, the best probe layer and the clock baseline.
  Phase I link: transformer top-1 error on test rows where the best probe is right vs. wrong about age_prev,
  overall and in the Feudal window (+1..+10).

Outputs
  reports/probe_age.csv         one row per probe layer / baseline (balanced accuracy, CI, accuracy, n)
  reports/probe_feudal.csv      per offset: n, share "Feudal or later" with CI for label, probe and clock
  reports/probe_link.csv        top-1 error by probe right/wrong, overall and Feudal window
  reports/probe_age.md          all numbers, method, findings
  figures/phase2/probe_layers.png/.svg, figures/phase2/probe_feudal.png/.svg

Usage: python scripts/40_probe_age.py [--resamples 1000] [--seed 42]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INTERNALS = ROOT / "data" / "internals"
REPORTS = ROOT / "reports"
FIGS = ROOT / "figures" / "phase2"
AGE_NAMES = {1: "Dark", 2: "Feudal", 3: "Castle", 4: "Imperial"}
CLASSES = np.array([1, 2, 3, 4])
LAYERS = [f"layer_{i}" for i in range(5)]
LAYER_LABELS = ["0\nembedding", "1\nblock 1", "2\nblock 2", "3\nblock 3", "4\nblock 4"]
FEUDAL_TOKEN = 26
OFFSETS = np.arange(-10, 31)
LINK_WINDOW = (1, 10)
EXPECTED = {"val": 21_018, "test": 21_031}

C_LABEL, C_PROBE, C_CLOCK = "#191919", "#257de0", "#f47230"
INK, INK_2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#efefef"


# --------------------------------------------------------------------------------------------- checks
def step0(idx: pd.DataFrame, hidden, pred: pd.DataFrame) -> None:
    """Print the input checks; raise SystemExit on the first failure."""
    fails = []
    for k in LAYERS:
        if hidden[k].shape[0] != len(idx):
            fails.append(f"{k}: {hidden[k].shape[0]} rows vs. index {len(idx)}")
    counts = idx["split"].value_counts().to_dict()
    print(f"Index rows {len(idx):,}; layer rows {[hidden[k].shape[0] for k in LAYERS]}; split counts {counts}")
    if counts != EXPECTED:
        fails.append(f"split counts {counts} != {EXPECTED}")
    it, pt = idx[idx["split"] == "test"], pred[pred["split"] == "test"]
    m = it.merge(pt, on=["session_id", "step"], how="outer", indicator=True, suffixes=("", "_p"))
    both = (m["_merge"] == "both").sum()
    dup = it.duplicated(["session_id", "step"]).sum() + pt.duplicated(["session_id", "step"]).sum()
    tok = (m["true_token"] == m["true_token_p"]).all()
    print(f"Test join with predictions.parquet on session_id + step: {both:,} matched, "
          f"{len(m) - both} unmatched, {dup} duplicate keys, true_token agrees: {tok}")
    if both != len(it) or both != len(pt) or dup or not tok:
        fails.append("test rows do not join 1:1 with predictions.parquet")
    for col in ("age", "age_prev"):
        if not set(idx[col].unique()) <= set(CLASSES):
            fails.append(f"{col} has codes outside 1..4")
        print(f"\n{col} per split (1 Dark, 2 Feudal, 3 Castle, 4 Imperial):")
        print(pd.crosstab(idx["split"], idx[col], margins=True).to_string())
    if fails:
        raise SystemExit("Step 0 failed:\n  " + "\n  ".join(fails))
    print("\nStep 0: all checks passed.\n")


# ------------------------------------------------------------------------------------------ bootstrap
def session_confusions(y: np.ndarray, yhat: np.ndarray, sess: np.ndarray, n_sess: int) -> np.ndarray:
    """(sessions, 4, 4) confusion counts, true class x predicted class."""
    c = np.zeros((n_sess, 4, 4))
    np.add.at(c, (sess, y - 1, yhat - 1), 1)
    return c


def bal_acc(conf: np.ndarray) -> np.ndarray:
    """Balanced accuracy of (..., 4, 4) confusion counts: mean recall over classes present in y."""
    support = conf.sum(-1)
    recall = np.divide(np.diagonal(conf, axis1=-2, axis2=-1), support, out=np.full(support.shape, np.nan),
                       where=support > 0)
    return np.nanmean(recall, -1)


def pct_ci(a: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(a, [2.5, 97.5])
    return float(lo), float(hi)


# ------------------------------------------------------------------------------------------- baselines
def clock_table(minute: np.ndarray, age: np.ndarray) -> pd.Series:
    """Most common age per minute (ties -> lower age), forward-filled over all minutes 0..max."""
    t = pd.crosstab(minute, age).idxmax(axis=1)
    return t.reindex(range(0, int(max(minute.max(), 200)) + 1)).ffill().astype(int)


def clock_predict(table: pd.Series, minute: np.ndarray) -> np.ndarray:
    return table.reindex(np.clip(minute, 0, table.index.max())).to_numpy()


# --------------------------------------------------------------------------------------------- figures
def style() -> None:
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK_2, "ytick.color": INK_2, "svg.fonttype": "none"})


def plot_layers(res: pd.DataFrame, out: Path) -> None:
    style()
    fig, ax = plt.subplots(figsize=(6.4, 3.8), facecolor="white")
    probes = res[res["method"] == "probe"].sort_values("layer")
    clock = res[res["method"] == "clock"].iloc[0]
    major = res[res["method"] == "majority"].iloc[0]
    ax.axhspan(clock["ci_lo"], clock["ci_hi"], color=C_CLOCK, alpha=0.12, lw=0)
    ax.axhline(clock["bal_acc"], color=C_CLOCK, lw=1.4, ls=(0, (4, 3)),
               label=f"clock baseline (age by minute), {clock['bal_acc']:.1%}")
    ax.axhline(major["bal_acc"], color=INK_2, lw=1.2, ls=":", label=f"majority class, {major['bal_acc']:.0%}")
    x = probes["layer"].to_numpy()
    ax.errorbar(x, probes["bal_acc"], yerr=[probes["bal_acc"] - probes["ci_lo"], probes["ci_hi"] - probes["bal_acc"]],
                fmt="o-", color=C_PROBE, lw=1.6, ms=6, capsize=3, label="linear probe on the layer output")
    for xi, v in zip(x, probes["bal_acc"]):
        ax.text(xi, v + 0.025, f"{v:.1%}", ha="center", va="bottom", fontsize=8, color=C_PROBE)
    ax.set_xticks(x, LAYER_LABELS)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Balanced accuracy (test)")
    ax.set_xlabel("Layer")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_title("Probing the hidden states for the current age (age_prev)", loc="left", fontsize=10,
                 fontweight="bold")
    fig.text(0.01, -0.07, "Trained on val, evaluated on test; bars and band: 95 % CI, bootstrap over test "
             "sessions (1,000 resamples).", fontsize=7, color=INK_2)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_feudal(t: pd.DataFrame, gap: float, best: int, out: Path) -> None:
    style()
    fig = plt.figure(figsize=(8, 4.6), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[4, 1], hspace=0.08)
    ax, axn = fig.add_subplot(gs[0]), None
    axn = fig.add_subplot(gs[1], sharex=ax)
    ax.axvspan(1, gap, color=SHADE, lw=0, zorder=0, label="age-up in progress (median)")
    ax.axvline(0, color=INK_2, lw=1, zorder=1)
    for key, color, lab in (("label", C_LABEL, "label (age_prev)"), ("probe", C_PROBE, f"probe, layer {best}"),
                            ("clock", C_CLOCK, "clock baseline")):
        ax.fill_between(t["offset"], t[f"{key}_lo"], t[f"{key}_hi"], color=color, alpha=0.12, lw=0)
        ax.plot(t["offset"], t[f"{key}_share"], color=color, lw=1.8, label=lab)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel('Share "Feudal or later"')
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(labelbottom=False)
    ax.legend(loc="center right", frameon=False, fontsize=8)
    ax.set_title("Age read from the hidden state around the Feudal Age command (test split)", loc="left",
                 fontsize=10, fontweight="bold")
    axn.bar(t["offset"], t["n"], width=0.8, color="#b3b3b3", lw=0)
    axn.set_yticks([0, int(t["n"].max())])
    axn.set_ylabel("n", rotation=0, ha="right", va="center")
    axn.set_xlabel("Decisions relative to the Feudal Age command (0 = the command is the predicted step)")
    axn.set_xlim(OFFSETS[0] - 0.5, OFFSETS[-1] + 0.5)
    for a in (ax, axn):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def median_gap(age: str = "Feudal Age") -> float:
    """Median command -> reached gap in steps, from reports/ageup_check.md (as 23_ageup_slide.py)."""
    for line in (REPORTS / "ageup_check.md").read_text(encoding="utf-8").splitlines():
        if line.startswith(f"| {age} |"):
            return float([c.strip() for c in line.strip("|").split("|")][6].split()[0])
    raise ValueError(f"{age} not found in reports/ageup_check.md")


# ------------------------------------------------------------------------------------------------ main
def fmt(v: float, lo: float, hi: float) -> str:
    return f"{v:.1%} [{lo:.1%}, {hi:.1%}]"


def fpp(v: float, lo: float, hi: float) -> str:
    """Difference of two rates in percentage points."""
    return f"{v * 100:+.1f} pp [{lo * 100:+.1f}, {hi * 100:+.1f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    idx = pd.read_parquet(INTERNALS / "index.parquet")
    hidden = np.load(INTERNALS / "hidden.npz")
    pred = pd.read_parquet(ROOT / "data" / "processed" / "predictions.parquet")
    step0(idx, hidden, pred)

    va, te = (idx["split"] == "val").to_numpy(), (idx["split"] == "test").to_numpy()
    tidx = idx[te].reset_index(drop=True)
    sess_codes, sess_ids = pd.factorize(tidx["session_id"])
    n_sess = len(sess_ids)
    boot = np.random.default_rng(args.seed).integers(0, n_sess, size=(args.resamples, n_sess))
    groups_val = idx.loc[va, "session_id"].to_numpy()

    rows, test_pred, boot_ba = [], {}, {}

    def score(name: str, method: str, layer, label: str, y: np.ndarray, yhat: np.ndarray, cv=np.nan) -> None:
        conf = session_confusions(y, yhat, sess_codes, n_sess)
        ba = float(bal_acc(conf.sum(0)))
        assert abs(ba - balanced_accuracy_score(y, yhat)) < 1e-9
        bs = bal_acc(conf[boot].sum(1))
        boot_ba[name] = bs
        lo, hi = pct_ci(bs)
        rows.append({"name": name, "method": method, "layer": layer, "label": label, "bal_acc": ba,
                     "ci_lo": lo, "ci_hi": hi, "accuracy": float((y == yhat).mean()), "val_cv_bal_acc": cv,
                     "n_test_rows": len(y), "n_test_sessions": n_sess, "n_train_rows": int(va.sum())})

    for label in ("age_prev", "age"):
        y_va, y_te = idx.loc[va, label].to_numpy(), idx.loc[te, label].to_numpy()
        for li, layer in enumerate(LAYERS):
            X = hidden[layer].astype(np.float32)
            # selection on val only: 5-fold CV grouped by session
            cv_scores = []
            for tr, ho in GroupKFold(n_splits=5).split(X[va], y_va, groups_val):
                sc = StandardScaler().fit(X[va][tr])
                clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)
                clf.fit(sc.transform(X[va][tr]), y_va[tr])
                cv_scores.append(balanced_accuracy_score(y_va[ho], clf.predict(sc.transform(X[va][ho]))))
            sc = StandardScaler().fit(X[va])
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(sc.transform(X[va]), y_va)
            yhat = clf.predict(sc.transform(X[te]))
            name = f"probe_{layer}" + ("" if label == "age_prev" else "_age")
            score(name, "probe", li, label, y_te, yhat, float(np.mean(cv_scores)))
            if label == "age_prev":
                test_pred[li] = yhat
            print(f"{label:8s} {layer}: val CV {np.mean(cv_scores):.1%}, test bal. acc {rows[-1]['bal_acc']:.1%} "
                  f"[{rows[-1]['ci_lo']:.1%}, {rows[-1]['ci_hi']:.1%}], acc {rows[-1]['accuracy']:.1%}")

    # baselines (age_prev, clock = minute_prev)
    y_va, y_te = idx.loc[va, "age_prev"].to_numpy(), tidx["age_prev"].to_numpy()
    ctab = clock_table(idx.loc[va, "minute_prev"].to_numpy(), y_va)
    clock_hat = clock_predict(ctab, tidx["minute_prev"].to_numpy())
    score("clock", "clock", np.nan, "age_prev", y_te, clock_hat)
    switch = {a: int(ctab[ctab >= a].index.min()) for a in (2, 3, 4) if (ctab >= a).any()}
    print(f"Clock baseline (minute_prev -> age_prev, val): first minute predicted Feudal/Castle/Imperial = "
          f"{switch}; test bal. acc {rows[-1]['bal_acc']:.1%}")
    maj = int(pd.Series(y_va).mode().iloc[0])
    score("majority", "majority", np.nan, "age_prev", y_te, np.full_like(y_te, maj))

    res = pd.DataFrame(rows)
    main_res = res[res["label"] == "age_prev"]
    probes = main_res[main_res["method"] == "probe"]
    best = int(probes.loc[probes["val_cv_bal_acc"].idxmax(), "layer"])
    best_test = int(probes.loc[probes["bal_acc"].idxmax(), "layer"])
    res["best_by_val_cv"] = (res["method"] == "probe") & (res["layer"] == best) & (res["label"] == "age_prev")
    d = boot_ba[f"probe_layer_{best}"] - boot_ba["clock"]
    d_lo, d_hi = pct_ci(d)
    d_pt = float(probes.loc[probes["layer"] == best, "bal_acc"].iloc[0] - res.loc[res["name"] == "clock", "bal_acc"].iloc[0])
    d01 = boot_ba[f"probe_layer_{best}"] - boot_ba["probe_layer_0"]
    d01_pt = float(probes.loc[probes["layer"] == best, "bal_acc"].iloc[0] - probes.loc[probes["layer"] == 0, "bal_acc"].iloc[0])
    REPORTS.mkdir(exist_ok=True)
    res.round(4).to_csv(REPORTS / "probe_age.csv", index=False)
    print(f"\nBest layer by val CV: {best} (best on test: {best_test}). Probe - clock: "
          f"{fpp(d_pt, d_lo, d_hi)}; best - layer 0: {fpp(d01_pt, *pct_ci(d01))}")

    # per-class recall of best probe and clock (for the report)
    recalls = {}
    for nm, yh in (("probe", test_pred[best]), ("clock", clock_hat)):
        recalls[nm] = {AGE_NAMES[a]: float((yh[y_te == a] == a).mean()) for a in CLASSES}

    # ---------------------------------------------------------------------- Feudal alignment (test)
    pt = pred[pred["split"] == "test"].reset_index(drop=True)
    cmd_step = pt[pt["true_token"] == FEUDAL_TOKEN].groupby("session_id")["step"].min().sort_index()
    n_all = pt["session_id"].nunique()
    print(f"\nFeudal anchor: {len(cmd_step)} of {n_all} test sessions have the command ({n_all - len(cmd_step)} skipped).")
    tidx["probe"] = test_pred[best]
    tidx["clock"] = clock_hat
    tidx = tidx.merge(pt[["session_id", "step", "is_top1"]], on=["session_id", "step"], how="left", validate="1:1")
    d_ = tidx[tidx["session_id"].isin(cmd_step.index)]
    off = d_["step"].to_numpy() - cmd_step.loc[d_["session_id"]].to_numpy()
    tidx["offset"] = np.nan
    tidx.loc[d_.index, "offset"] = off
    keep = (off >= OFFSETS[0]) & (off <= OFFSETS[-1])
    rws = pd.Index(cmd_step.index).get_indexer(d_["session_id"].to_numpy()[keep])
    fboot = np.random.default_rng(args.seed).integers(0, len(cmd_step), size=(args.resamples, len(cmd_step)))
    ft = pd.DataFrame({"offset": OFFSETS})
    for key, col in (("label", "age_prev"), ("probe", "probe"), ("clock", "clock")):
        m = np.full((len(cmd_step), len(OFFSETS)), np.nan)
        m[rws, off[keep] - OFFSETS[0]] = (d_[col].to_numpy()[keep] >= 2).astype(float)
        if key == "label":
            ft["n"] = np.sum(~np.isnan(m), 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ft[f"{key}_share"] = np.nansum(m, 0) / np.sum(~np.isnan(m), 0)
            s = np.nansum(m[fboot], 1) / np.sum(~np.isnan(m[fboot]), 1)
        ft[f"{key}_lo"], ft[f"{key}_hi"] = np.nanpercentile(s, [2.5, 97.5], axis=0)
    ft["n_sessions_anchor"] = len(cmd_step)
    ft["probe_layer"] = best
    ft.round(4).to_csv(REPORTS / "probe_feudal.csv", index=False)

    # ---------------------------------------------------------------------- Phase I link (test, best layer)
    tidx["probe_right"] = tidx["probe"] == tidx["age_prev"]
    tidx["err"] = 1.0 - tidx["is_top1"].astype(float)
    win = tidx["offset"].between(*LINK_WINDOW)
    link_rows = []
    for scope, mask in (("all test steps", np.ones(len(tidx), bool)), (f"Feudal window +{LINK_WINDOW[0]}..+{LINK_WINDOW[1]}", win.to_numpy())):
        sub = tidx[mask]
        # per-session sums: (sessions, [right, wrong]) of errors and counts, resampled with the same idx
        e = np.zeros((n_sess, 2)); c = np.zeros((n_sess, 2))
        g = (~sub["probe_right"]).astype(int).to_numpy()
        sc_ = sess_codes[mask]
        np.add.at(e, (sc_, g), sub["err"].to_numpy())
        np.add.at(c, (sc_, g), 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            bs = e[boot].sum(1) / c[boot].sum(1)  # (resamples, 2)
        pt_ = e.sum(0) / c.sum(0)
        for gi, gname in enumerate(("probe right", "probe wrong")):
            lo, hi = pct_ci(bs[:, gi])
            link_rows.append({"scope": scope, "group": gname, "n_steps": int(c[:, gi].sum()),
                              "n_sessions": int((c[:, gi] > 0).sum()), "top1_err": pt_[gi], "ci_lo": lo, "ci_hi": hi})
        lo, hi = pct_ci(bs[:, 1] - bs[:, 0])
        link_rows.append({"scope": scope, "group": "wrong - right", "n_steps": int(c.sum()),
                          "n_sessions": int((c.sum(1) > 0).sum()), "top1_err": pt_[1] - pt_[0], "ci_lo": lo, "ci_hi": hi})
    link = pd.DataFrame(link_rows)
    link["probe_layer"] = best
    link.round(4).to_csv(REPORTS / "probe_link.csv", index=False)
    print("\nPhase I link (transformer top-1 error by probe right/wrong):")
    print(link.to_string(index=False))

    # ---------------------------------------------------------------------- figures
    gap = median_gap()
    plot_layers(main_res, FIGS / "probe_layers")
    plot_feudal(ft, gap, best, FIGS / "probe_feudal")

    # ---------------------------------------------------------------------- report
    write_report(res, best, best_test, (d_pt, d_lo, d_hi), (d01_pt, *pct_ci(d01)), switch, maj, recalls, ft, link,
                 len(cmd_step), n_all, gap, args)
    print("\nWrote reports/probe_age.csv, probe_feudal.csv, probe_link.csv, probe_age.md and "
          "figures/phase2/probe_layers.*, probe_feudal.*")


def write_report(res, best, best_test, dclock, d0, switch, maj, recalls, ft, link, n_anchor, n_all, gap, args) -> None:
    r = res.set_index("name")
    L = []
    L.append("# Phase II: probing the hidden states for the current age\n")
    L.append("Generated by `scripts/40_probe_age.py`. Test split: "
             f"{int(r.loc['clock', 'n_test_rows']):,} steps, {int(r.loc['clock', 'n_test_sessions'])} sessions; "
             f"probes trained on val ({int(r.loc['clock', 'n_train_rows']):,} steps).\n")
    L.append("## Method\n")
    L.append("- Label: `age_prev` (1 Dark, 2 Feudal, 3 Castle, 4 Imperial), the age at the last step the model has "
             "seen. `age` (the predicted step) only as a check.")
    L.append("- Per layer (0 = embedding incl. minute and run length, 1-4 = block outputs): StandardScaler fit on val, "
             "multinomial logistic regression (lbfgs, C = 1, `class_weight=\"balanced\"`) trained on val, evaluated "
             "on test.")
    L.append(f"- Metric: balanced accuracy; 95 % CI from a bootstrap over test sessions ({args.resamples:,} "
             f"resamples, seed {args.seed}), the same resamples for every method. Best layer chosen by 5-fold "
             "session-grouped CV on val (not on test).")
    L.append("- Clock baseline: most common `age_prev` per `minute_prev` (the clock the model has seen) in val, "
             "forward-filled for unseen minutes. Majority baseline: most common `age_prev` in val "
             f"({AGE_NAMES[maj]}).\n")
    L.append("## Probe per layer (label `age_prev`)\n")
    L.append("| Method | Val CV bal. acc | Test bal. acc [95 % CI] | Test accuracy |")
    L.append("|---|---|---|---|")
    for name, row in r[r["label"] == "age_prev"].iterrows():
        lab = f"probe layer {int(row['layer'])}" if row["method"] == "probe" else row["method"]
        if row["method"] == "probe" and int(row["layer"]) == best:
            lab += " (best by val CV)"
        cv = "" if np.isnan(row["val_cv_bal_acc"]) else f"{row['val_cv_bal_acc']:.1%}"
        L.append(f"| {lab} | {cv} | {fmt(row['bal_acc'], row['ci_lo'], row['ci_hi'])} | {row['accuracy']:.1%} |")
    L.append(f"\nn = {int(r.loc['clock', 'n_test_rows']):,} test steps in {int(r.loc['clock', 'n_test_sessions'])} "
             f"sessions for every row. Best layer by val CV: {best}; best on test: {best_test}.")
    L.append(f"Clock baseline switches (val): first minute predicted as Feudal / Castle / Imperial = "
             f"{', '.join(f'{AGE_NAMES[k]} {v}' for k, v in switch.items())}.\n")
    L.append(f"- Best probe (layer {best}) − clock baseline: {fpp(*dclock)}.")
    L.append(f"- Best probe (layer {best}) − layer 0: {fpp(*d0)}.\n")
    L.append("Recall per class (test):\n")
    L.append("| | " + " | ".join(AGE_NAMES.values()) + " |")
    L.append("|---|" + "---|" * 4)
    for nm, rec in recalls.items():
        lab = f"probe layer {best}" if nm == "probe" else "clock"
        L.append(f"| {lab} | " + " | ".join(f"{v:.1%}" for v in rec.values()) + " |")
    L.append("\n### Check: label `age` (the predicted step)\n")
    L.append("| Layer | Test bal. acc [95 % CI] | vs. `age_prev` |")
    L.append("|---|---|---|")
    for li in range(5):
        a, p = r.loc[f"probe_layer_{li}_age"], r.loc[f"probe_layer_{li}"]
        L.append(f"| {li} | {fmt(a['bal_acc'], a['ci_lo'], a['ci_hi'])} | {(a['bal_acc'] - p['bal_acc']) * 100:+.1f} pp |")
    L.append("")
    L.append("## Aligned on the Feudal Age command\n")
    L.append(f"Anchor as in `scripts/21_ageup_view.py`: first step whose true action is the Feudal Age research "
             f"command, test split; {n_anchor} of {n_all} sessions have one. Share of sessions classified "
             f"\"Feudal or later\" (age ≥ 2), 95 % CI from a bootstrap over the anchored sessions. Median command → "
             f"reached gap {gap:g} steps (`reports/ageup_check.md`). Full table: `reports/probe_feudal.csv`.\n")
    L.append(f"| Offset | n | Label (`age_prev`) | Probe layer {best} | Clock |")
    L.append("|---|---|---|---|---|")
    for _, row in ft.iterrows():
        if row["offset"] in (-10, -5, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30):
            L.append(f"| {int(row['offset']):+d} | {int(row['n'])} | "
                     + " | ".join(fmt(row[f'{k}_share'], row[f'{k}_lo'], row[f'{k}_hi']) for k in ("label", "probe", "clock")) + " |")
    L.append("")
    L.append(f"## Link to Phase I (test, probe layer {best})\n")
    L.append("Transformer top-1 error where the probe is right vs. wrong about `age_prev`; 95 % CI from the "
             "session bootstrap (difference: same resamples).\n")
    L.append("| Scope | Group | n steps | n sessions | Top-1 error [95 % CI] |")
    L.append("|---|---|---|---|---|")
    for _, row in link.iterrows():
        v = fpp(row["top1_err"], row["ci_lo"], row["ci_hi"]) if row["group"] == "wrong - right" \
            else fmt(row["top1_err"], row["ci_lo"], row["ci_hi"])
        L.append(f"| {row['scope']} | {row['group']} | {int(row['n_steps']):,} | {int(row['n_sessions'])} | {v} |")
    L.append("")
    L.append("## Findings\n")
    L.append("FINDINGS_PLACEHOLDER\n")
    L.append("## Proposed slide titles\n")
    L.append("TITLES_PLACEHOLDER\n")
    path = REPORTS / "probe_age.md"
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    text = "\n".join(L)
    # keep hand-written findings / titles across re-runs
    for key in ("Findings", "Proposed slide titles"):
        mo = re.search(rf"## {key}\n\n(.*?)(?=\n## |\Z)", old, re.S)
        ph = "FINDINGS_PLACEHOLDER" if key == "Findings" else "TITLES_PLACEHOLDER"
        if mo and ph not in mo.group(1):
            text = text.replace(ph, mo.group(1).strip())
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
