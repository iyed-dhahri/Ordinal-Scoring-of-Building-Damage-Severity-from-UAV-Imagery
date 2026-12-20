"""
utils/impact.py
===============
From dense damage predictions to counts of damaged buildings.

Per frame:
  * ground truth: buildings = connected components of the GT building mask
    (>= min_px pixels), each with its majority damage level;
  * prediction (end to end, no ground truth used): buildings = connected
    components of the PREDICTED building mask, each with a damage distribution
    q_b = mean of the per-pixel level distributions over its pixels.
    Expected count of level k: sum_b q_b[k]; its variance (independent
    buildings): sum_b q_b[k](1 - q_b[k])  (Poisson-binomial).
  * per GT building: mean predicted distribution over its GT pixels, for the
    calibration of building-level severity probabilities.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage


def _components(mask, min_px):
    lab, n = ndimage.label(mask)
    if n == 0:
        return lab, np.zeros(0, np.int64)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = np.nonzero(sizes >= min_px)[0]
    return lab, keep[keep > 0]


def frame_impact(gt_level, gt_bmask, pred_bmask, probs, min_px=16):
    """
    gt_level   (H,W) int  damage level 0..K-1 on GT building pixels (else ignored)
    gt_bmask   (H,W) bool GT building pixels
    pred_bmask (H,W) bool predicted building pixels
    probs      (K,H,W)    per-pixel level distribution
    -> dict of per-frame arrays
    """
    K = probs.shape[0]
    P = probs.reshape(K, -1)

    lab, ids = _components(gt_bmask, min_px)
    gt_counts = np.zeros(K, np.int64)
    gt_records = []                                  # (true level, q[0..K-1])
    if len(ids):
        flat = lab.ravel()
        n_reg = flat.max() + 1
        votes = np.bincount(flat * K + np.where(gt_bmask, gt_level, 0).ravel().astype(np.int64),
                            minlength=n_reg * K).reshape(n_reg, K)
        size = np.bincount(flat, minlength=n_reg)
        qsum = np.stack([np.bincount(flat, weights=P[k], minlength=n_reg) for k in range(K)], 1)
        for r in ids:
            t = int(votes[r].argmax())
            gt_counts[t] += 1
            gt_records.append((t, *(qsum[r] / size[r])))

    lab, ids = _components(pred_bmask, min_px)
    exp_counts = np.zeros(K); var_counts = np.zeros(K); hard = np.zeros(K, np.int64)
    if len(ids):
        flat = lab.ravel()
        n_reg = flat.max() + 1
        size = np.bincount(flat, minlength=n_reg)
        q = np.stack([np.bincount(flat, weights=P[k], minlength=n_reg) for k in range(K)], 1)
        q = q[ids] / size[ids, None]
        exp_counts = q.sum(0); var_counts = (q * (1 - q)).sum(0)
        hard = np.bincount(q.argmax(1), minlength=K)
    pb = pred_bmask.ravel()
    area = (P[:, pb]).sum(1)                         # predicted level-k building area
    gt_area = np.bincount(gt_level.ravel()[gt_bmask.ravel()], minlength=K)[:K]
    return {"gt_counts": gt_counts, "exp_counts": exp_counts, "var_counts": var_counts,
            "hard_counts": hard, "area_probs": area, "gt_area": gt_area,
            "gt_records": np.array(gt_records, float).reshape(-1, K + 1)}
