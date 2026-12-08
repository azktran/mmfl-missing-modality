"""Hình 2 của bài: kiến trúc + lịch modality mới (vẽ bằng matplotlib, xuất PDF vector).

  python scripts/make_arch_figure.py --out results/figures/architecture.pdf
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, MUTED, GRID = "#222222", "#666666", "#bbbbbb"
IMG, TXT, NEW = "#257de0", "#f47230", "#00b894"


def box(ax, x, y, w, h, text, fc="white", ec=INK, ls="-", fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.1, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal")


def arrow(ax, p, q, color=INK, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=1.0, ls=ls))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/architecture.pdf")
    a = ap.parse_args()
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    # --- client (trái)
    box(ax, 0.1, 2.3, 3.9, 3.9, "", fc="#f7f7f7", ec=GRID)
    ax.text(0.25, 5.95, "Client k (round t)", fontsize=8.5, color=MUTED, va="center")
    box(ax, 0.3, 4.6, 1.2, 0.7, "image", fc="#e7f1fb", ec=IMG)
    box(ax, 0.3, 3.1, 1.2, 0.7, "text", fc="#f9ece7", ec=TXT, ls="--")
    ax.text(0.9, 2.75, "only if text ∈ M_k(t)", fontsize=7, color=MUTED, ha="center")
    box(ax, 1.8, 4.6, 1.0, 0.7, "CLIP-I\n(frozen)", fs=7.5, fc="#f0efec")
    box(ax, 1.8, 3.1, 1.0, 0.7, "CLIP-T\n(frozen)", fs=7.5, fc="#f0efec")
    box(ax, 3.05, 4.6, 0.85, 0.7, "A_img", fs=8, ec=IMG)
    box(ax, 3.05, 3.1, 0.85, 0.7, "A_txt", fs=8, ec=TXT)
    for y in (4.95, 3.45):
        arrow(ax, (1.5, y), (1.8, y))
        arrow(ax, (2.8, y), (3.05, y))

    # --- fusion
    box(ax, 4.6, 3.55, 1.5, 1.3, "× mask\n⊕ mask bits\nfusion → head", fs=7.5)
    arrow(ax, (3.9, 4.95), (4.6, 4.45))
    arrow(ax, (3.9, 3.45), (4.6, 3.95))
    box(ax, 6.45, 3.85, 1.25, 0.7, "101\nclasses", fs=7.2, fc="#e5f4e4")
    arrow(ax, (6.1, 4.2), (6.45, 4.2))
    ax.text(4.0, 2.5, "modality dropout p: hide one modality\nof a complete sample during training",
            fontsize=7, color=MUTED, ha="left")

    # --- server (phải)
    box(ax, 8.4, 2.3, 5.9, 3.9, "", fc="#f7f7f7", ec=GRID)
    ax.text(8.55, 5.95, "Server: modality-aware FedAvg", fontsize=8.5, color=MUTED, va="center")
    box(ax, 8.6, 4.6, 3.2, 0.7, "A_img ← mean over\nclients with image", fs=6.8, ec=IMG)
    box(ax, 8.6, 3.6, 3.2, 0.7, "A_txt ← mean over\nclients with text", fs=6.8, ec=TXT)
    box(ax, 8.6, 2.6, 3.2, 0.7, "fusion, head ← mean over all", fs=6.8)
    box(ax, 12.0, 3.4, 2.15, 1.9, "AD-extend at T0:\nA_txt starts as\nidentity (up = 0)\n+ dropout on",
        fs=6.8, fc="#e5f4e4", ec=NEW)
    arrow(ax, (7.7, 4.2), (8.6, 4.2), color=MUTED, ls="--")
    ax.text(7.72, 4.33, "upload", fontsize=6.3, color=MUTED)

    # --- lịch modality (dưới)
    ax.plot([0.6, 13.8], [1.2, 1.2], color=INK, lw=1)
    for x, lab in ((0.6, "round 1"), (7.0, "T0 = 25"), (13.8, "50")):
        ax.plot([x, x], [1.08, 1.32], color=INK, lw=1)
        ax.text(x, 0.8, lab, ha="center", fontsize=7.5, color=INK)
    ax.add_patch(FancyBboxPatch((0.6, 1.45), 6.4, 0.35, boxstyle="square,pad=0", fc="#e7f1fb", ec=IMG))
    ax.text(3.8, 1.62, "all clients: image only", ha="center", va="center", fontsize=7.5)
    ax.add_patch(FancyBboxPatch((7.0, 1.45), 6.8, 0.35, boxstyle="square,pad=0", fc="#f9ece7", ec=TXT))
    ax.text(10.4, 1.62, "q = 20 / 50 / 80% of clients also get text (N2 / N1 / N3)", ha="center", va="center", fontsize=7.5)
    ax.text(0.6, 0.35, "Retrain: re-initialise at T0 · Naive: random A_txt, no dropout · AD-extend: identity A_txt + dropout",
            fontsize=7, color=MUTED)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.2)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=170)
    print("→", out)


if __name__ == "__main__":
    main()
