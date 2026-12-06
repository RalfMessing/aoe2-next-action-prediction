"""Generate the Phase II two-panel checkpoint trajectory figure from reports/checkpoint_gap.csv and checkpoint_per_token_gap.csv."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"
FIGURES = REPO / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

gap = pd.read_csv(REPORTS / "checkpoint_gap.csv")
# Deduplicate step 888 (best.pt == epoch_024.pt) so the curve has one marker per step
gap = gap[gap["checkpoint"] != "best.pt"].sort_values("step").reset_index(drop=True)
token_gap = pd.read_csv(REPORTS / "checkpoint_per_token_gap.csv")

tri_top1 = (gap["top1"] - gap["gap_top1_pts"] / 100.0).mean() * 100
tri_top5 = (gap["top5"] - gap["gap_top5_pts"] / 100.0).mean() * 100

plt.rcParams.update({
    "font.sans-serif": "DejaVu Sans",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.3), dpi=220)
fig.patch.set_facecolor("white")

# --- PANEL A: Overall Transformer vs Trigram across Training Steps ---
x_steps = gap["step"].values
top1_pct = gap["top1"].values * 100
top5_pct = gap["top5"].values * 100

ax1.plot(x_steps, top5_pct, marker="o", markersize=4.5, linewidth=2.2, color="#1f77b4", label="Transformer Top-5")
ax1.axhline(tri_top5, linestyle="--", linewidth=1.6, color="#1f77b4", alpha=0.75, label=f"Trigram Top-5 ({tri_top5:.1f}%)")

ax1.plot(x_steps, top1_pct, marker="s", markersize=4.5, linewidth=2.2, color="#d95f02", label="Transformer Top-1")
ax1.axhline(tri_top1, linestyle="--", linewidth=1.6, color="#d95f02", alpha=0.75, label=f"Trigram Top-1 ({tri_top1:.1f}%)")

best_row = gap[gap["step"] == 888].iloc[0]
ax1.scatter([888, 888], [best_row["top1"] * 100, best_row["top5"] * 100], s=100, zorder=5,
            facecolors="none", edgecolors="#222222", linewidths=1.8, label="Best Ckpt (Step 888 / Ep 24)")

ax1.annotate("Top-1 passes Trigram\nat Step 64 (Ep 2)",
             xy=(64, 36.84), xytext=(95, 21),
             fontsize=8.5, fontweight="bold", color="#b34d00",
             arrowprops=dict(arrowstyle="->", color="#b34d00", lw=1.2))

ax1.annotate("Top-5 passes Trigram\nat Step 111 (Ep 3)",
             xy=(111, 67.14), xytext=(150, 50),
             fontsize=8.5, fontweight="bold", color="#145685",
             arrowprops=dict(arrowstyle="->", color="#145685", lw=1.2))

ax1.annotate("+11.9 pp", xy=(888, 78.87), xytext=(550, 82.8), fontsize=8.8, fontweight="bold", color="#145685")
ax1.annotate("+5.2 pp", xy=(888, 41.85), xytext=(570, 45.8), fontsize=8.8, fontweight="bold", color="#b34d00")

ax1.set_xscale("symlog", linthresh=32)
ax1.set_xticks([0, 16, 32, 64, 128, 256, 512, 888])
ax1.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
ax1.set_xlim(-2, 1250)
ax1.set_ylim(0, 92)
ax1.set_xlabel("Training Step (log-spaced checkpoints, Ep 0–29)", fontsize=10, fontweight="bold", labelpad=8)
ax1.set_ylabel("Test Accuracy (%)", fontsize=10, fontweight="bold")
ax1.set_title("A. When the Transformer Overtakes Trigram", fontsize=11.5, fontweight="bold", loc="left", pad=10)
ax1.grid(True, linestyle=":", alpha=0.5)
ax1.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

# --- PANEL B: Per-Action Gap (Transformer - Trigram Top-1 pp) ---
ckpt_steps = [64, 128, 256, 512, 888]
gap_cols = ["gap64", "gap128", "gap256", "gap512", "gap888"]

selected_tokens = [
    ("Feudal Age", "#d62728", "-", "o", "Age-up (Feudal Age)"),
    ("Mill", "#2ca02c", "-", "s", "Opening Eco (Mill)"),
    ("Lumber Camp", "#17becf", "-", "^", "Opening Eco (Lumber Camp)"),
    ("Archer", "#9467bd", "-", "D", "Military (Archer)"),
    ("Knight", "#8c564b", "--", "v", "Military (Knight)"),
    ("Villager", "#7f7f7f", ":", "P", "Spam Eco (Villager)"),
    ("Farm", "#bcbd22", ":", "X", "Spam Eco (Farm)"),
]

ax2.axhline(0, color="#333333", linewidth=1.2, linestyle="-", alpha=0.8)
ax2.fill_between([55, 1000], 0, 48, color="#e8f5e9", alpha=0.35)
ax2.fill_between([55, 1000], -45, 0, color="#ffebee", alpha=0.35)

for tok_name, color, ls, marker, label in selected_tokens:
    row = token_gap[token_gap["name"] == tok_name].iloc[0]
    vals = [row[c] for c in gap_cols]
    ax2.plot(ckpt_steps, vals, color=color, linestyle=ls, marker=marker, markersize=5.5, linewidth=2.0, label=label)

ax2.annotate("Stage 1 (Step 128):\nOpening buildings jump ahead\n(Mill +23.8, Lumber +25.8 pp)",
             xy=(128, 25.8), xytext=(72, 36.5),
             fontsize=8.2, fontweight="bold", color="#1b6e23",
             arrowprops=dict(arrowstyle="->", color="#1b6e23", lw=1.1))

ax2.annotate("Stage 2 (Step 256):\nAge-ups & military flip positive\n(Feudal +23.7, Archer +24.2 pp)",
             xy=(256, 23.7), xytext=(330, 5.5),
             fontsize=8.2, fontweight="bold", color="#9e1c1c",
             arrowprops=dict(arrowstyle="->", color="#9e1c1c", lw=1.1))

ax2.annotate("Trigram wins slightly on\nrepeated economy (Villager −2.4 pp)",
             xy=(888, -2.4), xytext=(350, -17.5),
             fontsize=8.2, fontweight="bold", color="#555555",
             arrowprops=dict(arrowstyle="->", color="#555555", lw=1.1))

ax2.set_xscale("log", base=2)
ax2.set_xticks(ckpt_steps)
ax2.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
ax2.set_xlim(58, 1000)
ax2.set_ylim(-44, 48)
ax2.set_xlabel("Training Step (log2 scale)", fontsize=10, fontweight="bold", labelpad=8)
ax2.set_ylabel("Top-1 Accuracy Gap: Transformer − Trigram (pp)", fontsize=10, fontweight="bold")
ax2.set_title("B. Which Actions Drive the Lead (and When)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
ax2.grid(True, linestyle=":", alpha=0.5)
ax2.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92, ncol=2)

fig.suptitle(
    "Finding: Transformer overtakes Trigram in two stages — opening buildings by Step 128 (Ep 4), age-ups & military by Step 256 (Ep 7)",
    fontsize=12.5, fontweight="bold", y=0.98
)

plt.tight_layout(rect=[0, 0, 1, 0.94])
out_path = FIGURES / "phase2_checkpoint_trajectories.png"
plt.savefig(out_path, dpi=220)
print(f"Saved {out_path}")
