"""
paper/impact_analysis.py
========================
From damage maps to building counts, evaluated against ground truth.

Inputs: evaluate.py outputs (<eval-dir>/<split>_perimage_<run>.npz) and
paper/data/footprints.json.

1. Building counts per damage level, END TO END (predicted building footprints,
   no ground truth used at inference), compared with the ground-truth counts:
   totals over the split, per-frame MAE, soft (expected) vs hard (argmax) counts.
2. Uncertainty: per-frame 95% intervals from the Poisson-binomial variance,
   inflated by a dispersion factor fitted on VALIDATION (--fit --calib f.json
   on val; --calib f.json on test), and their empirical coverage. A second,
   area-based count estimator (predicted damaged area / mean training footprint)
   is reported next to the instance-based one.
3. Calibration of building-level damage probabilities on ground-truth
   footprints: Brier score, NLL, ranked probability score (RPS, the proper
   score for ordered outcomes) and top-label ECE.

    python paper/impact_analysis.py --eval-dir figures/val_T --split val --fit --calib paper/data/impact_calib.json
    python paper/impact_analysis.py --eval-dir figures/test_T --split test --calib paper/data/impact_calib.json
"""
from __future__ import annotations
import argparse, glob, json, os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = 4
LEVELS = ["intact", "minor", "major", "destroyed"]


def calibration(rec):
    """rec: (n, 1 + 1 + K) = image, true level, q_0..q_{K-1}."""
    y = rec[:, 1].astype(int)
    q = np.clip(rec[:, 2:], 1e-9, 1)
    q = q / q.sum(1, keepdims=True)
    onehot = np.eye(K)[y]
    brier = ((q - onehot) ** 2).sum(1).mean()
    nll = -np.log(q[np.arange(len(y)), y]).mean()
    rps = ((np.cumsum(q, 1) - np.cumsum(onehot, 1))[:, :-1] ** 2).sum(1).mean() / (K - 1)
    conf, pred = q.max(1), q.argmax(1)
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return {"n_buildings": int(len(y)), "brier": brier, "nll": nll, "rps": rps, "ece": ece,
            "acc": float((pred == y).mean())}


def area_counts(d, footprints):
    """Area-based estimator: predicted level-k building area / mean training
    footprint of a level-k building. Insensitive to footprint fragmentation."""
    return d["area_probs"] / np.asarray(footprints["mean_area_px"])[None]


def fit_dispersion(gt, est):
    """Var(count) ~ phi * max(est, 1): smallest phi giving >= 95% per-frame coverage."""
    z2 = (gt - est) ** 2 / np.maximum(est, 1.0) / 1.96 ** 2
    return float(max(1e-3, np.quantile(z2.ravel(), 0.95)))


def area_summary(d, footprints, phi):
    gt = d["gt_counts"].astype(float)
    est = area_counts(d, footprints)
    var = phi * np.maximum(est, 1.0)
    tot_gt, tot = gt.sum(0), est.sum(0)
    tot_sd = np.sqrt(var.sum(0))
    return {"total_gt": tot_gt, "total_exp": tot, "total_exp_sd": tot_sd,
            "rel_err_exp": (tot - tot_gt) / np.maximum(tot_gt, 1),
            "frame_mae_exp": np.abs(est - gt).mean(0),
            "coverage95": (np.abs(gt - est) <= 1.96 * np.sqrt(var)).mean(0),
            "total_in_ci": np.abs(tot - tot_gt) <= 1.96 * tot_sd}


def counts(d, phi):
    gt, ex, var, hard = (d[k].astype(float) for k in ("gt_counts", "exp_counts", "var_counts", "hard_counts"))
    sd = np.sqrt(phi * var + 1e-12)
    cover = (np.abs(gt - ex) <= 1.96 * sd)
    tot_gt, tot_ex, tot_hard = gt.sum(0), ex.sum(0), hard.sum(0)
    tot_sd = np.sqrt(phi * var.sum(0))
    return {"total_gt": tot_gt, "total_exp": tot_ex, "total_exp_sd": tot_sd, "total_hard": tot_hard,
            "rel_err_exp": (tot_ex - tot_gt) / np.maximum(tot_gt, 1),
            "rel_err_hard": (tot_hard - tot_gt) / np.maximum(tot_gt, 1),
            "frame_mae_exp": np.abs(ex - gt).mean(0), "frame_mae_hard": np.abs(hard - gt).mean(0),
            "coverage95": cover.mean(0),
            "total_in_ci": np.abs(tot_ex - tot_gt) <= 1.96 * tot_sd}


def fit_phi(d):
    """Smallest variance inflation giving >= 95% per-frame coverage, pooled over levels."""
    gt, ex, var = (d[k].astype(float) for k in ("gt_counts", "exp_counts", "var_counts"))
    z2 = ((gt - ex) ** 2) / np.maximum(var, 1e-6) / 1.96 ** 2
    return float(max(1.0, np.quantile(z2.ravel(), 0.95)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--phi", type=float, default=None, help="variance inflation (fit on val)")
    p.add_argument("--footprints", default=os.path.join(ROOT, "paper", "data", "footprints.json"))
    p.add_argument("--calib", default=None,
                   help="json written by --fit on validation (phi per run/estimator); applied as is")
    p.add_argument("--fit", action="store_true",
                   help="fit dispersion per run on this split and write --calib (validation only)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    fp = json.load(open(a.footprints))
    calib = json.load(open(a.calib)) if (a.calib and not a.fit) else {}
    fitted = {}
    files = sorted(glob.glob(os.path.join(a.eval_dir, f"{a.split}_perimage_*.npz")))
    res = {}
    for f in files:
        name = os.path.basename(f)[len(f"{a.split}_perimage_"):-4]
        d = np.load(f)
        if "gt_counts" not in d.files:
            print(f"[skip] {name}: evaluated with an older evaluate.py"); continue
        if a.fit:
            fitted[name] = {"phi_instances": fit_phi(d),
                            "phi_area": fit_dispersion(d["gt_counts"].astype(float), area_counts(d, fp))}
        cfit = fitted.get(name) or calib.get(name) or {"phi_instances": a.phi or 1.0, "phi_area": 1.0}
        phi = cfit["phi_instances"]
        c = counts(d, phi)
        ca = area_summary(d, fp, cfit["phi_area"])
        res[name] = {"phi": phi, "phi_area": cfit["phi_area"], "counts": c, "counts_area": ca,
                     "calibration": calibration(d["gt_building_probs"])}

    print(f"{a.split}: building counts per level (end to end), GT vs expected [hard]")
    for n, r in res.items():
        c = r["counts"]
        print(f"  {n:24s} phi={r['phi']:.2f}")
        for k in range(K):
            print(f"     {LEVELS[k]:9s} GT {c['total_gt'][k]:6.0f}  est {c['total_exp'][k]:7.1f}"
                  f" +- {1.96 * c['total_exp_sd'][k]:5.1f} [{c['total_hard'][k]:5.0f}]"
                  f"  rel.err {100 * c['rel_err_exp'][k]:+6.1f}% [{100 * c['rel_err_hard'][k]:+6.1f}%]"
                  f"  frame MAE {c['frame_mae_exp'][k]:.2f} [{c['frame_mae_hard'][k]:.2f}]"
                  f"  cover {100 * c['coverage95'][k]:.0f}%")
        ca = r["counts_area"]
        print(f"     area estimator (phi={r['phi_area']:.2f}): " + "  ".join(
            f"{LEVELS[k]} {ca['total_exp'][k]:.0f}+-{1.96 * ca['total_exp_sd'][k]:.0f}"
            f" ({100 * ca['rel_err_exp'][k]:+.1f}%, MAE {ca['frame_mae_exp'][k]:.2f}, cover {100 * ca['coverage95'][k]:.0f}%)"
            for k in range(K)))
        cal = r["calibration"]
        print(f"     calibration on {cal['n_buildings']} GT buildings: acc {cal['acc']:.3f} "
              f"Brier {cal['brier']:.3f} NLL {cal['nll']:.3f} RPS {cal['rps']:.4f} ECE {cal['ece']:.3f}")
    out = a.out or os.path.join(ROOT, "paper", "data", f"impact_{a.split}_{os.path.basename(a.eval_dir.rstrip('/'))}.json")
    json.dump(res, open(out, "w"), indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    print("saved", out)
    if a.fit and a.calib:
        json.dump(fitted, open(a.calib, "w"), indent=2)
        print("calibration (fit on", a.split, ") ->", a.calib)


if __name__ == "__main__":
    main()
