"""
paper/tables_round2.py
======================
Writes the LaTeX table bodies of the main study from the result files, so no
number in Section V is typed by hand:

  sections/generated/r2_accuracy.tex   accuracy, segmentation, calibration
  sections/generated/r2_counts.tex     count errors (instance vs area) + coverage
  sections/generated/r2_perm.tex       ordinal vs nominal permutation tests
  sections/generated/r2_macros.tex     \\newcommand values quoted in the text

    python paper/tables_round2.py
"""
from __future__ import annotations
import itertools, json, os, re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "paper", "data", "calib_r2")
OUT = os.path.join(ROOT, "paper", "sections", "generated")
CFGS = ["j6none", "j6ord", "f3nom", "f3ord"]
ID = {"j6none": "J/N", "j6ord": "J/O", "f3nom": "F/N", "f3ord": "F/O"}


def cfg(n):
    return re.match(r"segformer_(\w+?)_s\d", n).group(1)


def load(split):
    ev = json.load(open(os.path.join(ROOT, "figures", "r2", f"{split}_T", f"{split}_full.json")))
    im = json.load(open(os.path.join(D, f"impact_{split}.json")))
    by = {c: [] for c in CFGS}
    for r in ev:
        by[cfg(r["name"])].append((r, im[r["name"]]))
    return by


def ms(xs, f="{:.3f}", scale=1.0):
    xs = np.asarray(xs, float) * scale
    return f"${f.format(xs.mean())}\\pm{f.replace('+', '').format(xs.std(ddof=1))}$"


def perm(a, b):
    """one-sided exact permutation p for mean(b) > mean(a)."""
    x = np.r_[a, b]; n = len(a); obs = np.mean(b) - np.mean(a); hit = tot = 0
    for idx in itertools.combinations(range(len(x)), n):
        m = np.zeros(len(x), bool); m[list(idx)] = True
        tot += 1; hit += (x[~m].mean() - x[m].mean()) >= obs - 1e-12
    return hit / tot


def main():
    os.makedirs(OUT, exist_ok=True)
    V, T = load("val"), load("test")
    mac = {}

    # ---- accuracy / segmentation / calibration --------------------------------
    rows = []
    for c in CFGS:
        t = T[c]; v = V[c]
        rows.append(" & ".join([
            f"\\cfg{{{ID[c]}}}",
            ms([r["QWK"] for r, _ in v]), ms([r["QWK"] for r, _ in t]),
            ms([r["MAE"] for r, _ in t]),
            ms([r["F1_2"] for r, _ in t]), ms([r["F1_3"] for r, _ in t]),
            ms([r["mIoU_nobg"] for r, _ in t]), ms([r["bIoU"] for r, _ in t]),
            ms([i["calibration"]["nll"] for _, i in t]), ms([i["calibration"]["rps"] for _, i in t], "{:.4f}"),
            ms([i["calibration"]["ece"] for _, i in t]),
        ]) + r" \\")
    open(os.path.join(OUT, "r2_accuracy.tex"), "w").write("\n".join(rows) + "\n")

    # ---- counts ----------------------------------------------------------------
    rows = []
    for c in CFGS:
        cells = [f"\\cfg{{{ID[c]}}}"]
        for S in (V, T):
            inst = [np.mean(np.abs(i["counts"]["rel_err_exp"])) for _, i in S[c]]
            area = [np.mean(np.abs(i["counts_area"]["rel_err_exp"])) for _, i in S[c]]
            cells += [ms(inst, "{:.1f}", 100), ms(area, "{:.1f}", 100)]
        t = T[c]
        cells.append(ms([i["counts_area"]["rel_err_exp"][3] for _, i in t], "{:+.1f}", 100))
        cells.append(ms([np.mean(i["counts_area"]["coverage95"]) for _, i in t], "{:.1f}", 100))
        rows.append(" & ".join(cells) + r" \\")
    open(os.path.join(OUT, "r2_counts.tex"), "w").write("\n".join(rows) + "\n")

    # ---- permutation tests ------------------------------------------------------------
    rows = []
    metrics = [("mean $|$count error$|$ (\\%)", lambda i: np.mean(np.abs(i["counts_area"]["rel_err_exp"]))),
               ("$|$destroyed count error$|$ (\\%)", lambda i: abs(i["counts_area"]["rel_err_exp"][3]))]
    for name, f in metrics:
        cells = [name]
        for sname, S in (("val", V), ("test", T)):
            o = [f(i) for c in ("j6ord", "f3ord") for _, i in S[c]]
            n = [f(i) for c in ("j6none", "f3nom") for _, i in S[c]]
            p = perm(o, n)
            cells += [f"${100 * np.mean(o):.1f}$", f"${100 * np.mean(n):.1f}$", f"${p:.3f}$"]
            mac.setdefault(sname, []).append(p)
        rows.append(" & ".join(cells) + r" \\")
    open(os.path.join(OUT, "r2_perm.tex"), "w").write("\n".join(rows) + "\n")

    # ---- macros used in the text -----------------------------------------------------
    qv = {c: np.mean([r["QWK"] for r, _ in V[c]]) for c in CFGS}
    qt = {c: np.mean([r["QWK"] for r, _ in T[c]]) for c in CFGS}
    lines = [f"\\newcommand{{\\qwkTestMin}}{{{min(qt.values()):.3f}}}",
             f"\\newcommand{{\\qwkTestMax}}{{{max(qt.values()):.3f}}}",
             f"\\newcommand{{\\qwkValMin}}{{{min(qv.values()):.3f}}}",
             f"\\newcommand{{\\qwkValMax}}{{{max(qv.values()):.3f}}}",
             f"\\newcommand{{\\permValMin}}{{{min(mac['val']):.3f}}}",
             f"\\newcommand{{\\permValMax}}{{{max(mac['val']):.3f}}}",
             f"\\newcommand{{\\permTestMin}}{{{min(mac['test']):.3f}}}",
             f"\\newcommand{{\\permTestMax}}{{{max(mac['test']):.3f}}}"]
    open(os.path.join(OUT, "r2_macros.tex"), "w").write("\n".join(lines) + "\n")
    print("written to", OUT)
    for f in sorted(os.listdir(OUT)):
        print("==", f); print(open(os.path.join(OUT, f)).read())


if __name__ == "__main__":
    main()
