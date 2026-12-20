"""
utils/metrics.py
================
Ordinal metrics on building pixels + segmentation mIoU.

QWK   Quadratic Weighted Kappa: chance-corrected agreement where a disagreement
      costs the SQUARE of its level distance. The headline metric -- it is what
      makes "destroyed predicted as intact" far worse than "major as destroyed".
MAE   mean number of severity levels the prediction is off by.
F1    per damage level (watch the rare severe levels).
mIoU  segmentation quality; reported over all classes and excluding background.
"""
from __future__ import annotations
import numpy as np
import torch


class Ordinal:
    def __init__(self, k=4):
        self.k = k
        self.cm = np.zeros((k, k), np.float64)

    @torch.no_grad()
    def add(self, pred, true, valid):
        m = valid.reshape(-1).bool()
        p = pred.reshape(-1)[m].cpu().numpy()
        t = true.reshape(-1)[m].cpu().numpy()
        keep = (t >= 0) & (t < self.k)
        self.cm += np.bincount(t[keep] * self.k + p[keep],
                               minlength=self.k ** 2).reshape(self.k, self.k)

    def qwk(self):
        O, n = self.cm, self.cm.sum()
        if n == 0:
            return 0.0
        w = (np.arange(self.k)[:, None] - np.arange(self.k)[None, :]) ** 2 / (self.k - 1) ** 2
        E = np.outer(O.sum(1), O.sum(0)) / n
        d = (w * E).sum()
        return float(1 - (w * O).sum() / d) if d > 0 else 0.0

    def mae(self):
        O, n = self.cm, self.cm.sum()
        if n == 0:
            return 0.0
        d = np.abs(np.arange(self.k)[:, None] - np.arange(self.k)[None, :])
        return float((d * O).sum() / n)

    def f1(self):
        out = []
        for c in range(self.k):
            tp = self.cm[c, c]
            den = 2 * tp + (self.cm[:, c].sum() - tp) + (self.cm[c, :].sum() - tp)
            out.append(float(2 * tp / den) if den > 0 else 0.0)
        return out


class Segmentation:
    def __init__(self, n=6, ignore=255):
        self.n, self.ignore = n, ignore
        self.cm = np.zeros((n, n), np.float64)

    @torch.no_grad()
    def add(self, pred, true):
        p = pred.reshape(-1).cpu().numpy()
        t = true.reshape(-1).cpu().numpy()
        keep = t != self.ignore
        p, t = p[keep], t[keep]
        self.cm += np.bincount(t * self.n + p, minlength=self.n ** 2).reshape(self.n, self.n)

    def per_class_iou(self):
        inter = np.diag(self.cm)
        union = self.cm.sum(1) + self.cm.sum(0) - inter
        return [float(x) for x in np.divide(inter, union,
                out=np.zeros_like(inter), where=union > 0)]

    def miou(self, exclude=()):
        iou = self.per_class_iou()
        vals = [v for i, v in enumerate(iou) if i not in exclude]
        return float(np.mean(vals)) if vals else 0.0
