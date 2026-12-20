"""
tools/fit_temperatures.py
=========================
Pick, per run, the temperature minimising the pixel NLL of the damage-level
distribution on ground-truth building pixels of the VALIDATION split
(evaluate.py writes pixel_nll_by_T). Output: {run name: T} for
`evaluate.py --temperatures`.

    python tools/fit_temperatures.py figures/val_T1/val_full.json paper/data/temperatures.json
"""
import json, sys

rows = json.load(open(sys.argv[1]))
out = {}
for r in rows:
    nll = {float(t): v for t, v in r["pixel_nll_by_T"].items()}
    t = min(nll, key=nll.get)
    out[r["name"]] = t
    print(f"{r['name']:28s} T={t:<5} NLL {nll[1.0]:.4f} -> {nll[t]:.4f}")
json.dump(out, open(sys.argv[2], "w"), indent=2)
