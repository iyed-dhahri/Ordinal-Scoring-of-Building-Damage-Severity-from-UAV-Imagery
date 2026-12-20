"""
tools/footprint_stats.py
========================
Mean building footprint (in pixels of the evaluation frame, 1024x768) per damage
level, from the TRAINING labels only. Used by the area-based count estimator
(utils/impact.py): count_k = predicted level-k building area / mean footprint_k.

Buildings are connected components of the GT building mask with >= min_px
pixels, assigned their majority level -- the same definition as the ground-truth
counts in utils/impact.frame_impact.

    python tools/footprint_stats.py --data ./rescue --out paper/data/footprints.json
"""
from __future__ import annotations
import argparse, json, os, sys
from glob import glob
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset import find_split, remap  # noqa: E402
from utils.impact import _components  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
EVAL_HW = (768, 1024)
MIN_PX = 16


def one(path):
    m = Image.open(path).resize(EVAL_HW[::-1], Image.NEAREST)
    _, ordi, bmask = remap(np.asarray(m).astype(np.int64))
    lab, ids = _components(bmask.astype(bool), MIN_PX)
    out = []
    flat = lab.ravel(); lv = np.where(bmask.astype(bool), ordi, 0).ravel()
    if len(ids):
        n = flat.max() + 1
        votes = np.bincount(flat * 4 + lv, minlength=n * 4).reshape(n, 4)
        size = np.bincount(flat, minlength=n)
        out = [(int(votes[r].argmax()), int(size[r])) for r in ids]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="./rescue")
    p.add_argument("--out", default="paper/data/footprints.json")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    _, lbl = find_split(a.data, "train")
    masks = sorted(glob(os.path.join(lbl, "*.png")))
    with Pool(a.workers) as pool:
        recs = [r for rs in pool.map(one, masks, chunksize=16) for r in rs]
    recs = np.array(recs)
    res = {"split": "train", "eval_hw": EVAL_HW, "min_px": MIN_PX, "n_buildings": int(len(recs)),
           "mean_area_px": [float(recs[recs[:, 0] == k, 1].mean()) for k in range(4)],
           "median_area_px": [float(np.median(recs[recs[:, 0] == k, 1])) for k in range(4)],
           "count": [int((recs[:, 0] == k).sum()) for k in range(4)]}
    print(json.dumps(res, indent=1))
    json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
