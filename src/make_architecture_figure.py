"""Draw the RL-BanglaBERT architecture / training diagram (paper Figure 1).

    python src/make_architecture_figure.py --out figures/fig_architecture

The diagram describes the method only; it deliberately contains no results
(v1 printed result numbers inside the architecture figure).
"""
import argparse

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, LINE = "#191919", "#555555", "#8a8a8a"
FILL = {"io": "#f3f3f3", "enc": "#e3eefc", "head": "#fdeadf", "value": "#efeafc",
        "ce": "#e2f5ef", "ppo": "#fdf1d6", "ref": "#ececec", "sel": "#e3eefc"}
EDGE = {"io": "#9c9c9c", "enc": "#257de0", "head": "#f47230", "value": "#6a4ce2",
        "ce": "#00a888", "ppo": "#d28e05", "ref": "#7a7a7a", "sel": "#257de0"}


def box(ax, x, y, w, h, kind, title, lines=(), title_size=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.4))
    n = len(lines)
    top = y + h / 2 + ((n * 2.1) / 2 + 1.2 if n else 0.0)
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=INK)
    for i, t in enumerate(lines):
        ax.text(x + w / 2, top - 3.0 - i * 2.6, t, ha="center", va="center", fontsize=8.6, color=MUTED)


def arrow(ax, p, q, style="-|>", ls="-", color=LINE, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, lw=1.3, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/fig_architecture")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(8.4, 11.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 134)
    ax.axis("off")

    # ---------------- model ----------------
    box(ax, 22, 124, 56, 7, "io", "Input: Bangla restaurant review")
    box(ax, 18, 112, 64, 8.5, "enc", "Text normalizer + WordPiece tokenizer", ["csebuetnlp normalizer; truncation at 128, dynamic padding"])
    box(ax, 18, 97.5, 64, 10.5, "enc", "BanglaBERT encoder (csebuetnlp/banglabert)",
        ["ELECTRA-base discriminator: 12 layers, hidden size 768"])
    box(ax, 30, 87, 40, 6.5, "enc", "[CLS] representation (768)")
    arrow(ax, (50, 124), (50, 120.6))
    arrow(ax, (50, 112), (50, 108.6))
    arrow(ax, (50, 97.5), (50, 94.1))

    hy, hh = 67, 15
    box(ax, 2, hy, 31, hh, "head", "Aspect head",
        ["Dropout 0.1, Linear 768→384", "LayerNorm, ReLU, Dropout 0.1", "Linear 384→5"])
    box(ax, 34.5, hy, 31, hh, "head", "Sentiment head",
        ["Dropout 0.1, Linear 768→384", "LayerNorm, ReLU, Dropout 0.1", "Linear 384→3"])
    box(ax, 67, hy, 31, hh, "value", "Value head (critic)",
        ["Linear 768→384, ReLU", "Dropout 0.1, Linear 384→1", "used only by PPO"])
    for x in (17.5, 50, 82.5):
        arrow(ax, (50, 87), (x, hy + hh + 0.6))

    # ---------------- training ----------------
    ax.plot([2, 98], [61.5, 61.5], color="#cfcfcf", lw=1)
    ax.text(50, 58.6, "Hybrid fine-tuning, initialised from the trained baseline (every baseline weight is reused)",
            ha="center", fontsize=9.6, fontweight="bold", color=INK)
    ax.text(50, 55.6, "each step = one clean mini-batch (CE) followed by one perturbed mini-batch (PPO); batch 32, lr 5e-6",
            ha="center", fontsize=8.6, color=MUTED)

    box(ax, 2, 33, 44, 19, "ce", "Clean batch: supervised step",
        ["L = CE(aspect) + CE(sentiment) + 0.4 · KL(π_ref ‖ π_θ)",
         "the KL term limits drift from the baseline", "(dropout on)"])
    box(ax, 54, 33, 44, 19, "ppo", "Perturbed batch: PPO step",
        ["1. rollout: sample (a, s) ~ π_θ, store log π_old", "2. reward R (below), advantage R − V",
         "3. 4 clipped updates (ε = 0.1):", "L = L_clip + 0.5 L_V − 0.01 H + 0.4 KL"], title_size=10)
    box(ax, 54, 17, 44, 12.5, "ppo", "Reward",
        ["R = (a✓ + s✓ + both✓) · 1.2", "+ 0.15 · both✓ · conf − 0.5 · both✗"], title_size=10)
    box(ax, 2, 17, 44, 12.5, "ref", "Frozen reference π_ref",
        ["copy of the trained supervised baseline (all", "weights), no gradient; KL term of both steps"],
        title_size=10)
    arrow(ax, (76, 29.5), (76, 32.9))          # reward feeds the PPO step
    arrow(ax, (24, 29.5), (24, 32.9), ls="--")  # reference feeds the KL term

    box(ax, 2, 1.5, 96, 12, "sel", "Checkpoint selection (validation data only)",
        ["score = ½ · (clean val acc + perturbed val acc), only if clean val acc ≥ baseline val acc − 0.01",
         "epoch 0 (the baseline itself) is a candidate; early stopping, patience 8; the test sets are never used"],
        title_size=10)
    arrow(ax, (50, 52), (50, 13.6))             # after every epoch -> selection
    ax.text(50.8, 23.0, "after every epoch", fontsize=8, color=MUTED, ha="left", va="center", rotation=90)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
