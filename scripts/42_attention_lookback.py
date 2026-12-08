#!/usr/bin/env python3
"""Phase II, attention: how far back does the model look, and is that different when it is wrong?

For every test prediction, the attention of the predicting position is stored "by distance"
(data/internals/attention.npz, last axis: 0 = last action seen, 1 = the one before, ...).
This script turns that into one number per prediction and layer, the *half distance*: how many
actions back you have to go until half of the attention is used up. Small = the model looks at the
last few actions, large = it looks far back.

Fair comparison: early steps have little history (a step at window position 5 cannot look further
than 5 back) and are also predicted correctly more often. Comparing them directly would make correct
predictions look "short-sighted" for that reason alone. So only predictions with at least
HISTORY_MIN actions of history are compared (the unfiltered numbers are printed for contrast).

Outputs:
  figures/phase2/attention_lookback.png   cumulative attention over distance, correct vs. wrong, per layer
  reports/attention_lookback.csv          half distance per layer: mean correct, mean wrong, difference + 95 % CI

Usage: python scripts/42_attention_lookback.py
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
FIGURE = ROOT / 'figures/phase2/attention_lookback.png'
REPORT = ROOT / "reports/attention_lookback.csv"

HISTORY_MIN = 32 # take only predictions which are atleast this far back
DISTANCE_MAX = 64 # Plot x-axis
N_BOOT = 1000 # bootstrap resamples over the sessions for the confidence interval
COLOR = {True: "#0f766e", False: "#c2410c"}
LABEL = {True: "correct", False: "wrong"}

def load() -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Test rows with is_top1, and per layer the attention averaged over the 4 heads, shape (rows, 128)."""
    index = pd.read_parquet(INTERNALS / "index.parquet")
    attention = np.load(INTERNALS / "attention.npz")
    # attention.npz: Just includes the test split. The attention_rows indicate the rows of index.parquet
    rows = index.iloc[attention["attention_rows"]].reset_index(drop=True)

    # "is_top1" is the transformers first guess joined via session_id, step, as everywhere else
    predictions = pd.read_parquet(PREDICTIONS, columns=["session_id", "step", "is_top1"])
    rows = rows.merge(predictions, on=["session_id", "step"], how="left", validate="one_to_one")
    if rows["is_top1"].isna().any():
        raise ValueError("attention rows without a prediction: internals and predictions are out of sync")

    # Array for each layer (0 - 3). Averaging of all four heads gives one attention for each row of a prediction
    layers = sorted(k for k in attention.files if k.startswith("layer_"))
    per_layer = [attention[k].astype(np.float32).mean(axis=1) for k in layers]
    return rows, per_layer


def half_distance(weights: np.ndarray) -> np.ndarray:
    """Per row: number of steps back until the cumulative attention reaches 50 %.

    cumsum adds up the attention from distance 0 onwards; counting the positions that are still below
    0.5 gives the distance at which half of the attention is used up.
    """

    return (np.cumsum(weights, axis=1) < 0.5).sum(axis=1)


def bootstrap_diff(values: np.ndarray, correct: np.ndarray, sessions: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95 % interval of mean(wrong) - mean(correct), resampling whole sessions (rows of one game are not independent)."""
    
    rng = np.random.default_rng(seed)
    ids, inverse = np.unique(sessions, return_inverse=True)
    groups = [np.flatnonzero(inverse == i) for i in range(len(ids))]          # row numbers per session
    diffs = []

    for _ in range(N_BOOT):
        # draw as many sessions as there are, with replacement, and take all their rows
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        v, c = values[pick], correct[pick]
        diffs.append(v[~c].mean() - v[c].mean())
    return tuple(np.percentile(diffs, [2.5, 97.5]))


def main() -> None:
    rows, per_layer = load()
    correct = rows["is_top1"].to_numpy(bool)
    enough = rows["window_pos"].to_numpy() >= HISTORY_MIN      # fairness filter
    sessions = rows["session_id"].to_numpy()

    print(f"{len(rows):,} test predictions, {enough.sum():,} with >= {HISTORY_MIN} actions of history "
          f"(top-1 there {correct[enough].mean():.1%}, below {correct[~enough].mean():.1%})")
    
    results = []
    fig, axes = plt.subplots(1, len(per_layer), figsize=(4.2 * len(per_layer), 4.2), sharey=True)
    distance = np.arange(DISTANCE_MAX)

    for layer, (weights, ax) in enumerate(zip(per_layer, axes)):
        half = half_distance(weights)
        lo, hi = bootstrap_diff(half[enough], correct[enough], sessions[enough])
        results.append({
            "layer": layer + 1,
            "half_distance_correct": half[enough & correct].mean(),
            "half_distance_wrong": half[enough & ~correct].mean(),
            "diff_wrong_minus_correct": half[enough & ~correct].mean() - half[enough & correct].mean(),
            "ci_low": lo, "ci_high": hi,
            "unfiltered_correct": half[correct].mean(), "unfiltered_wrong": half[~correct].mean(),
        })

        # get one curve for each group -> the average cumulative attention over distance
        for is_correct in (True, False):
            pick = enough & (correct == is_correct)
            curve = np.cumsum(weights[pick], axis=1).mean(axis=0)[:DISTANCE_MAX]
            ax.plot(distance, curve, color=COLOR[is_correct], lw=2.2,
                    label=f"{LABEL[is_correct]} (n={pick.sum():,})")
            
        ax.axhline(0.5, color="#999", lw=0.8, ls="--")                           # 50 % line
        mean_half = half[enough].mean()
        ax.axvline(mean_half, color="#555", lw=0.8, ls=":")

        ax.text(mean_half + 1.5, 0.08, f"half of the attention\nwithin ~{mean_half:.0f} actions",
                fontsize=8.5, color="#333")
        
        ax.set_title(f"Layer {layer + 1}", loc="left", fontweight="bold")
        ax.set_xlabel("actions back from the prediction")
        ax.set_xlim(0, DISTANCE_MAX - 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)

        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("share of attention used up")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle(f"How far back does the transformer look? Test predictions with ≥ {HISTORY_MIN} actions "
                 "of history, attention averaged over heads", x=0.01, ha="left", fontweight="bold")
    
    fig.tight_layout()

    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=200)

    table = pd.DataFrame(results)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    table.round(2).to_csv(REPORT, index=False)

    print(table.round(1).to_string(index=False))
    print(f"wrote {FIGURE.relative_to(ROOT)} and {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()