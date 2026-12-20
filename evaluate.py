"""
evaluate.py
===========
Evaluate trained runs on the held-out TEST split and emit the ablation table
and figures. Test numbers are the ones that go in the paper (val was used for
model selection).

    python evaluate.py --runs runs/* --data ../rescue --split test --out figures
"""
from __future__ import annotations
import argparse, csv, json, os, sys, traceback
from glob import glob

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import (RescueNet, find_split, NUM_CLASSES, NUM_LEVELS,
                          IGNORE, SEMANTIC_TO_LEVEL, CLASS_NAMES)
from models.net import build_from_ckpt, n_params
from losses.corn import (level_from_output, level_probs, composed_semantic,
                         building_from_output)
from utils.impact import frame_impact
from utils.metrics import Ordinal, Segmentation
from utils.plots import ablation_figure, confusion_figure


TEMPS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)


@torch.no_grad()
def run_one(ckpt, data, split, batch, workers, dev, allow_legacy=False, limit=None, T=1.0):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    if "code" not in ck and not allow_legacy:
        raise RuntimeError(f"{ckpt} predates the fixed training code (no 'code' "
                           f"revision stored); retrain it or pass --allow-legacy")
    model = build_from_ckpt(ck).to(dev)
    model.load_state_dict(ck["model"]); model.eval()

    i_d, l_d = find_split(data, split)
    ds = RescueNet(i_d, l_d, "eval", eval_size=ck.get("eval_size", 1024), limit=limit)
    dl = DataLoader(ds, batch, num_workers=workers, pin_memory=True)

    K, C = NUM_LEVELS, NUM_CLASSES
    om = Ordinal(K)
    sm = Segmentation(C, IGNORE)          # composed six-class map (as deployed)
    hm = Segmentation(C, IGNORE)          # raw six-class semantic head (joint models)
    bm = Segmentation(2, IGNORE)          # building vs rest
    img_cm = np.zeros((len(ds), K, K), np.int64)      # per-image pixel confusion
    img_seg = np.zeros((len(ds), C, C), np.int64)
    bldg, impact = [], {k: [] for k in ("gt_counts", "exp_counts", "var_counts", "hard_counts",
                                         "area_probs", "gt_area")}
    nll_T = np.zeros(len(TEMPS)); n_bpx = 0       # pixel NLL on GT building pixels
    gt_recs = []
    n = 0
    for b in dl:
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        out = model(b["image"])
        for k, v in out.items():
            if v is not None and not torch.isfinite(v).all():
                raise RuntimeError(f"{ckpt}: non-finite '{k}' output")
        lvl = level_from_output(out, SEMANTIC_TO_LEVEL, K)
        comp = composed_semantic(out, SEMANTIC_TO_LEVEL, K)
        pb = building_from_output(out)
        probs = level_probs(out, SEMANTIC_TO_LEVEL, K, T)
        bmk = b["building_mask"].bool()
        tl = b["ordinal"].clamp(0, K - 1)
        for ti, tt in enumerate(TEMPS):
            pt = level_probs(out, SEMANTIC_TO_LEVEL, K, tt).gather(1, tl[:, None])[:, 0]
            nll_T[ti] += float(-torch.log(pt[bmk].clamp_min(1e-9)).sum())
        n_bpx += int(bmk.sum())
        om.add(lvl, b["ordinal"], b["building_mask"])
        sm.add(comp, b["semantic"])
        bm.add(pb.long(), b["building_mask"].long())
        if out["semantic"].shape[1] == C:
            hm.add(out["semantic"].argmax(1), b["semantic"])
        for j in range(lvl.shape[0]):
            t, pl = b["ordinal"][j], lvl[j]
            m = b["building_mask"][j].bool()
            img_cm[n] = torch.bincount(t[m] * K + pl[m], minlength=K * K).reshape(K, K).cpu().numpy()
            ts, ps = b["semantic"][j].reshape(-1), comp[j].reshape(-1)
            img_seg[n] = torch.bincount(ts * C + ps, minlength=C * C).reshape(C, C).cpu().numpy()
            sem_np, pb_np = b["semantic"][j].cpu().numpy(), pb[j].cpu().numpy()
            bldg += [(n,) + r for r in building_level(sem_np, pl.cpu().numpy(), pb_np)]
            fi = frame_impact(np.where(m.cpu().numpy(), t.cpu().numpy(), 0), m.cpu().numpy(),
                              pb_np, probs[j].cpu().numpy())
            for k in impact:
                impact[k].append(fi[k])
            gt_recs.append(np.c_[np.full(len(fi["gt_records"]), n), fi["gt_records"]])
            n += 1

    f1 = om.f1()
    return {"name": os.path.basename(os.path.dirname(ckpt)),
            "arch": ck["arch"], "head": ck["head"], "sem": ck.get("sem", "joint6"),
            "sev": ck.get("sev", "ordinal" if ck["head"] == "ordinal" else "none"),
            "seed": ck.get("seed", 0), "preproc": ck["preproc"],
            "focal": ck.get("focal", "?"), "code": ck.get("code", "legacy")[:12],
            "params_M": round(n_params(model), 2), "epoch": ck["epoch"],
            "QWK": om.qwk(), "MAE": om.mae(),
            "mIoU": sm.miou(), "mIoU_nobg": sm.miou(exclude={0}),
            "mIoU_nobg_semhead": hm.miou(exclude={0}) if hm.cm.sum() else None,
            "bIoU": bm.per_class_iou()[1],
            "temperature": T, "pixel_nll_by_T": dict(zip(map(str, TEMPS), (nll_T / max(n_bpx, 1)).tolist())),
            **{f"F1_{i}": f1[i] for i in range(NUM_LEVELS)},
            "per_class_iou": sm.per_class_iou(),
            "confusion": om.cm.tolist(),
            "_per_image": {"cm": img_cm, "seg": img_seg,
                           "buildings": np.array(bldg, np.int64).reshape(-1, 4),
                           **{k: np.array(v) for k, v in impact.items()},
                           "gt_building_probs": np.concatenate(gt_recs, 0),
                           "files": np.array([os.path.basename(f) for f in ds.files])}}


def building_level(sem, lvl, pbmask, min_px=16):
    """One record per ground-truth building region (connected component of a
    single damage class): (true level, majority predicted level, detected),
    detected = at least half its pixels are predicted as some building class."""
    from scipy import ndimage
    recs = []
    isb = np.asarray(pbmask, bool).ravel()
    lv = lvl.ravel().astype(np.int64)
    for cls, l in SEMANTIC_TO_LEVEL.items():
        lab, k = ndimage.label(sem == cls)
        if not k:
            continue
        idx = lab.ravel()
        sizes = np.bincount(idx, minlength=k + 1)
        votes = np.bincount(idx * NUM_LEVELS + lv,
                            minlength=(k + 1) * NUM_LEVELS).reshape(k + 1, NUM_LEVELS)
        det = np.bincount(idx, weights=isb, minlength=k + 1)
        for r in range(1, k + 1):
            if sizes[r] >= min_px:
                recs.append((l, int(votes[r].argmax()), int(det[r] >= 0.5 * sizes[r])))
    return recs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True,
                   help="run dirs (each containing best.pt), e.g. runs/*")
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="figures")
    p.add_argument("--limit", type=int, default=None, help="first N images (smoke tests)")
    p.add_argument("--temperatures", default=None,
                   help="json {run name: T} fitted on validation (pixel NLL); default T=1")
    p.add_argument("--allow-legacy", action="store_true",
                   help="also evaluate checkpoints written by the pre-fix code")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows, failed = [], []
    for r in a.runs:
        cp = r if r.endswith(".pt") else os.path.join(r, "best.pt")
        if not os.path.exists(cp):
            print(f"[skip] no checkpoint at {cp}"); continue
        print(f"evaluating {cp} ...", flush=True)
        try:
            T = json.load(open(a.temperatures)).get(os.path.basename(os.path.dirname(cp)), 1.0) \
                if a.temperatures else 1.0
            rows.append(run_one(cp, a.data, a.split, a.batch, a.workers, dev,
                                a.allow_legacy, a.limit, T))
        except Exception:
            traceback.print_exc()
            failed.append(cp)
    if failed:
        print(f"\n[FAIL] {len(failed)} checkpoint(s) could not be evaluated: {failed}")
    if not rows:
        sys.exit("nothing evaluated")

    rows.sort(key=lambda r: -r["QWK"])
    cols = ["name", "sem", "sev", "seed", "preproc", "focal", "code", "epoch",
            "QWK", "MAE", "mIoU_nobg", "bIoU", "F1_0", "F1_1", "F1_2", "F1_3"]
    with open(os.path.join(a.out, f"{a.split}_table.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows:
            w.writerow([round(r[c], 4) if isinstance(r[c], float) else r[c] for c in cols])
    for r in rows:                                     # per-image data for bootstrap
        np.savez_compressed(os.path.join(a.out, f"{a.split}_perimage_{r['name']}.npz"),
                            **r.pop("_per_image"))
    json.dump(rows, open(os.path.join(a.out, f"{a.split}_full.json"), "w"), indent=2)

    print(f"\n### {a.split} results\n")
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])
                                for c in cols) + " |")

    ablation_figure(rows, a.out, f"{a.split}_ablation.png")
    for r in rows:
        confusion_figure(r["confusion"], r["name"], a.out)
    # per-class IoU table (diagnoses which class limits mIoU)
    print("\nper-class IoU:")
    print("| name | " + " | ".join(CLASS_NAMES) + " |")
    print("|" + "---|" * (len(CLASS_NAMES) + 1))
    for r in rows:
        print(f"| {r['name']} | " + " | ".join(f"{v:.3f}" for v in r["per_class_iou"]) + " |")
    print(f"\nsaved -> {a.out}/")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
