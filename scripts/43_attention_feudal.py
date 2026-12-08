#!/usr/bin/env python3
"""Phase II, attention around the Feudal Age click: where does the model get the age-up from?

Same anchor as scripts/21_ageup_view.py and Ralf's probe: per test session the FIRST step whose true action
is the Feudal Age research command (token 26). "Offset" = step - anchor step, so offset 0 is the step at
which the model has to predict the click itself, +1 the step right after it, and so on.

Three questions, one panel each (layer 4 = last layer unless stated otherwise):
  A  After the click: how much attention goes to the click itself, compared with what it would get if the
     model spread its attention evenly over everything it can see ("even share")?
  B  Right before the click (offset 0): which earlier actions does the model look at?
     "Lift" = attention share / even share; above 1 = looked at more than its share.
  C  Early vs. late age-ups (split at the median click minute): top-1 accuracy at offset 0 for transformer
     and trigram, plus how much of the available history holds half of the attention.

Outputs:
  figures/phase2/attention_feudal.png   the three panels
  reports/attention_feudal.csv          panel A per offset (mean + 95 % CI over sessions)
  reports/attention_feudal_actions.csv  panel B per action and layer
  printed summary                        numbers for the slide and the speaker notes

Usage: python scripts/43_attention_feudal.py
"""

from __future__ import annotations
from pathlib import Path

import matplotlib

matplotlib.use("Agg") # wirte image files, do not ever open a window
import matplotlib.pyplot as plt
import numpy as np 
import pandas as pd


# Save all paths relative to the repo root; Ensures to work in every directory
ROOT = Path(__file__).resolve().parent.parent
INTERNALS = ROOT / "data/internals"
PREDICTIONS = ROOT / "data/processed/predictions.parquet"
VOCAB = ROOT / "data/processed/vocab.csv"
FIGURE = ROOT / "figures/phase2/attention_feudal.png"
REPORT_OFFSETS = ROOT / "reports/attention_feudal.csv"
REPORT_ACTIONS = ROOT / "reports/attention_feudal_actions.csv"

FEUDAL_TOKEN = 26   # "Feudal Age" in vocab.csv (Same token as in Scripts 21)   
AFTER = range(1, 11)       # offsets +1 to +10, for "after" window
N_BOOT = 1000              # bootstrap resamples over sessions
SEED = 42                  # seed from Ralf'scriüt
TOP_ACTIONS = 6            # actions shown in panel B
TEAL, ORANGE, GREY = "#0f766e", "#c2410c", "#8a8a8a"


def load() -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Test rows (with offset to the Feudal click), attention per layer and the action names.

    Returns
      rows      one row per test prediction, in the same order as the attention arrays
      attention shape (layers, rows, 128): attention averaged over the 4 heads, last axis = "actions back"
      names     token_id -> action name
    """
    index = pd.read_parquet(INTERNALS / "index.parquet")
    npz = np.load(INTERNALS / "attention.npz")
    # attention.npz holds the test split. The attention_rows says which index rows these are
    rows = index.iloc[npz["attention_rows"]].reset_index(drop=True)

    # is_top1 / tri_is_top1: Was the transformers / tri guess right?
    predictions = pd.read_parquet(PREDICTIONS, columns=["session_id", "step", "is_top1", "tri_is_top1"])
    rows = rows.merge(predictions, on=["session_id", "step"], how="left", validate="one_to_one")

    #Anchor: The first step of the session whose true action is the feudal age click (so a session without one drop out)
    anchor = rows.loc[rows["true_token"] == FEUDAL_TOKEN].groupby("session_id")["step"].min()
    rows["anchor"] = rows["session_id"].map(anchor)          # NaN for a sessions with no feudal click
    rows["offset"] = rows["step"] - rows["anchor"]

    layers = sorted(k for k in npz.files if k.startswith("layer_"))
    attention = np.stack([npz[k].astype(np.float32).mean(axis=1) for k in layers])   # the mean over four heads
    names = pd.read_csv(VOCAB).set_index("token_id")["name"]
    return rows, attention, names


def bootstrap_mean(values: np.ndarray, seed: int = SEED) -> tuple[float, float, float]:
    """Mean and 95 % CI. One value per session here, so resampling values = resampling sessions."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (N_BOOT, len(values)))].mean(axis=1)
    return values.mean(), *np.percentile(means, [2.5, 97.5])


def panel_a(rows: pd.DataFrame, attention: np.ndarray) -> pd.DataFrame:
    """Attention on the click itself for offsets +1..+10, per layer, vs. the even share.

    How to find the click in the "actions back" axis: at offset +k the model sits k steps after the click.
    Distance 0 is the last action it has seen (step - 1), so the click (step - k) is at distance k - 1.
    The even share is 1 / (number of positions it can see) = 1 / (window_pos + 1).
    """
    out = []
    for offset in AFTER:
        
        pick = np.flatnonzero(rows["offset"].to_numpy() == offset)       # one row per anchored session
        distance = offset - 1
        even = 1.0 / (rows["window_pos"].to_numpy()[pick] + 1)
        row = {"offset": offset, "n_sessions": len(pick)}
        row["even_share"], row["even_lo"], row["even_hi"] = bootstrap_mean(even)
        
        for layer in range(attention.shape[0]):
            on_click = attention[layer, pick, distance]
            mean, lo, hi = bootstrap_mean(on_click)
            row |= {f"layer{layer + 1}": mean, f"layer{layer + 1}_lo": lo, f"layer{layer + 1}_hi": hi}
        out.append(row)
    return pd.DataFrame(out)


def panel_b(rows: pd.DataFrame, attention: np.ndarray, names: pd.Series) -> pd.DataFrame:
    """At offset 0: attention share per earlier action vs. its even share, per layer.

    Every position the model can see is translated back into the action that stood there:
    distance d -> step - 1 - d. If that is below 0, the position is the start token (BOS).
    """
    token_at = rows.set_index(["session_id", "step"])["true_token"]       # (session, step) -> action
    pick = np.flatnonzero(rows["offset"].to_numpy() == 0)
    records = []

    for i in pick:
        session, step, window_pos = rows.at[i, "session_id"], rows.at[i, "step"], rows.at[i, "window_pos"]
        
        for distance in range(window_pos + 1):                           # only positions inside the window
            earlier = step - 1 - distance
            action = "start (BOS)" if earlier < 0 else names[token_at[(session, earlier)]]
            records.append({"row": i, "action": action, "even": 1.0 / (window_pos + 1),
                            **{f"layer{layer + 1}": attention[layer, i, distance]
                               for layer in range(attention.shape[0])}})
    long = pd.DataFrame(records)
    
    # The sum per action and prediction first and then average over the predicitions (can occur multiple times)
    per_row = long.groupby(["row", "action"]).sum(numeric_only=True)
    table = per_row.groupby("action").sum() / len(pick)
    
    for layer in range(attention.shape[0]):
        table[f"lift{layer + 1}"] = table[f"layer{layer + 1}"] / table["even"]

    return table.sort_values("even", ascending=False)


def panel_c(rows: pd.DataFrame, attention: np.ndarray) -> pd.DataFrame:
    """Early vs. late age-ups at offset 0: accuracies and how much history holds half of the attention."""
    at_click = rows[rows["offset"] == 0].copy()
    split = at_click["minute"].median()
    at_click["group"] = np.where(at_click["minute"] <= split, f"early (≤ {split:.0f} min)", f"late (> {split:.0f} min)")
    last = attention[-1, at_click.index.to_numpy()]
    half = (np.cumsum(last, axis=1) < 0.5).sum(axis=1)                    # actions back until 50 % attention
    at_click["half_share"] = (half + 1) / (at_click["window_pos"] + 1)    # as part of the visible history
    out = []

    for group, g in at_click.groupby("group", sort=False):
        row = {"group": group, "n_sessions": len(g), "median_minute": g["minute"].median()}
        
        for col, name in (("is_top1", "transformer"), ("tri_is_top1", "trigram"), ("half_share", "half_share")):
            row[name], row[f"{name}_lo"], row[f"{name}_hi"] = bootstrap_mean(g[col].to_numpy(float))
        out.append(row)

    return pd.DataFrame(out)


def plot(a: pd.DataFrame, b: pd.DataFrame, c: pd.DataFrame, n_layers: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0, 0.85]})

    # A: The attention on the click after it happend
    ax = axes[0]
    last = f"layer{n_layers}"
    ax.fill_between(a["offset"], a[f"{last}_lo"], a[f"{last}_hi"], color=TEAL, alpha=0.18, lw=0)
    ax.plot(a["offset"], a[last], color=TEAL, lw=2.4, marker="o", label=f"layer {n_layers} (last)")
    ax.plot(a["offset"], a["layer1"], color=TEAL, lw=1.4, ls="--", alpha=0.7, label="layer 1")
    ax.plot(a["offset"], a["even_share"], color=GREY, lw=1.8, ls=":", label="even share")
    ax.set_xticks(list(AFTER))
    ax.set_xlabel("steps after the Feudal Age click")
    ax.set_ylabel("attention on the click itself")
    ax.set_ylim(0, None)
    ax.set_title("A  After the click, the model keeps looking at it", loc="left", fontweight="bold", fontsize=11)
    ax.legend(frameon=False)

    # B: Which actions get attention directly before the click (the largest even share first = most common actions)
    ax = axes[1]
    shown = b.head(TOP_ACTIONS).iloc[::-1]                                 # reversed: biggest at the top
    y = np.arange(len(shown))
    ax.barh(y + 0.2, shown["lift1"], height=0.38, color="#99d5cc", label="layer 1")
    ax.barh(y - 0.2, shown[f"lift{n_layers}"], height=0.38, color=TEAL, label=f"layer {n_layers}")
    ax.axvline(1, color=GREY, ls=":", lw=1.5)
    ax.set_yticks(y, shown.index)
    ax.set_xlabel("attention ÷ even share  (1 = as much as its share)")
    ax.set_title("B  What it looks at before the click", loc="left", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, loc="upper right")

    # C: early vs. late age-ups
    ax = axes[2]
    x = np.arange(len(c))

    for shift, model, color in ((-0.2, "transformer", TEAL), (0.2, "trigram", ORANGE)):
        err = [c[model] - c[f"{model}_lo"], c[f"{model}_hi"] - c[model]]
        ax.bar(x + shift, c[model], width=0.38, color=color, yerr=err, capsize=3, label=model)

        for xi, v in zip(x + shift, c[model]):                              # value inside the bar, clear of the CI
            ax.text(xi, 0.03, f"{v:.0%}", ha="center", fontsize=10, color="white", fontweight="bold")

    ax.set_xticks(x, [f"{g}\nn={n}" for g, n in zip(c["group"], c["n_sessions"])])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("top-1 accuracy on the Feudal click")
    ax.set_title("C  Early vs. late age-ups", loc="left", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, loc="upper right")

    for ax in axes:
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("Attention around the Feudal Age click (test, 177 sessions with a click, attention averaged over heads, "
                 "95 % CI over sessions)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=200)


def main() -> None:
    rows, attention, names = load()
    n_layers = attention.shape[0]
    print(f"{rows['anchor'].notna().groupby(rows['session_id']).first().sum()} of "
          f"{rows['session_id'].nunique()} test sessions have a Feudal Age click")

    a = panel_a(rows, attention)
    b = panel_b(rows, attention, names)
    c = panel_c(rows, attention)
    plot(a, b, c, n_layers)
    a.round(4).to_csv(REPORT_OFFSETS, index=False)
    b.round(4).to_csv(REPORT_ACTIONS)

    last = f"layer{n_layers}"
    print("\nA  attention on the click itself (last layer) vs. even share:")
    for _, r in a[a["offset"].isin([1, 5, 10])].iterrows():
        print(f"   +{int(r.offset):<2} {r[last]:.1%} [{r[f'{last}_lo']:.1%}, {r[f'{last}_hi']:.1%}]"
              f"  even {r.even_share:.1%}  -> x{r[last] / r.even_share:.1f}")
        
    print("\nB  offset 0, most common actions in view (attention share / even share = lift):")
    cols = ["even", "layer1", "lift1", last, f"lift{n_layers}"]
    print(b.head(TOP_ACTIONS)[cols].round(2).to_string())
    print("\nC  early vs. late age-ups at offset 0:")
    print(c[["group", "n_sessions", "median_minute", "transformer", "trigram", "half_share"]].round(2).to_string(index=False))
    print(f"\nwrote {FIGURE.relative_to(ROOT)}, {REPORT_OFFSETS.relative_to(ROOT)}, {REPORT_ACTIONS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()