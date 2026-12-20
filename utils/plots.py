"""
utils/plots.py
==============
Training curves (written every epoch) and the ablation comparison figure.
"""
from __future__ import annotations
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEVELS = ["intact", "minor", "major", "destroyed"]


def _series(hist, key):
    xs = [r["epoch"] for r in hist if r.get(key) is not None]
    ys = [r[key] for r in hist if r.get(key) is not None]
    return xs, ys


def curves(hist, out):
    """2x2 training panel: loss, QWK, MAE, mIoU (train vs val)."""
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for a, (tk, vk, title, lim) in zip(ax.ravel(), [
            ("train_loss", "val_loss", "loss", None),
            ("train_QWK", "QWK", "QWK (higher better)", (0, 1)),
            ("train_MAE", "MAE", "MAE in levels (lower better)", None),
            ("train_mIoU", "mIoU_nobg", "mIoU excl. background", (0, 1))]):
        for k, lb in ((tk, "train"), (vk, "val")):
            xs, ys = _series(hist, k)
            if xs:
                a.plot(xs, ys, lw=2, label=lb)
        a.set_title(title); a.set_xlabel("epoch"); a.grid(alpha=.3); a.legend()
        if lim:
            a.set_ylim(*lim)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "curves.png"), dpi=140)
    plt.close(fig)


def ablation_figure(rows, out, fname="ablation.png"):
    """
    rows: list of dicts with keys name, QWK, MAE, mIoU_nobg, F1_0..F1_3.
    Bars for the three headline metrics + grouped per-level F1.
    """
    names = [r["name"] for r in rows]
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.6))
    for a, (k, title, better) in zip(ax[:3], [
            ("QWK", "QWK", "higher"), ("MAE", "MAE (levels)", "lower"),
            ("mIoU_nobg", "mIoU excl. bg", "higher")]):
        v = [r.get(k, np.nan) for r in rows]
        b = a.bar(names, v, color="tab:blue")
        a.set_title(f"{title} — {better} better")
        a.tick_params(axis="x", rotation=25); a.grid(alpha=.3, axis="y")
        if k != "MAE":
            a.set_ylim(0, 1)
        for bb, vv in zip(b, v):
            a.text(bb.get_x() + bb.get_width() / 2, vv, f"{vv:.3f}",
                   ha="center", va="bottom", fontsize=9)
    x = np.arange(4); w = .8 / max(len(rows), 1)
    for i, r in enumerate(rows):
        ax[3].bar(x + i * w, [r.get(f"F1_{k}", np.nan) for k in range(4)], w, label=r["name"])
    ax[3].set_xticks(x + w * (len(rows) - 1) / 2); ax[3].set_xticklabels(LEVELS)
    ax[3].set_ylim(0, 1); ax[3].set_title("per-level F1"); ax[3].legend(fontsize=8)
    ax[3].grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname), dpi=150)
    plt.close(fig)


def confusion_figure(cm, name, out):
    """Row-normalised 4x4 damage confusion matrix."""
    cm = np.asarray(cm, float)
    rs = cm.sum(1, keepdims=True)
    n = np.divide(cm, rs, out=np.zeros_like(cm), where=rs > 0)
    fig, a = plt.subplots(figsize=(5.2, 4.6))
    im = a.imshow(n, cmap="Blues", vmin=0, vmax=1)
    a.set_xticks(range(4)); a.set_xticklabels(LEVELS, rotation=30)
    a.set_yticks(range(4)); a.set_yticklabels(LEVELS)
    a.set_xlabel("predicted"); a.set_ylabel("true")
    a.set_title(f"damage confusion — {name}")
    for i in range(4):
        for j in range(4):
            a.text(j, i, f"{n[i,j]:.2f}", ha="center", va="center", fontsize=9,
                   color="white" if n[i, j] > .5 else "black")
    fig.colorbar(im, fraction=.046); fig.tight_layout()
    fig.savefig(os.path.join(out, f"confusion_{name}.png"), dpi=150)
    plt.close(fig)
