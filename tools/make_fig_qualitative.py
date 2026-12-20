"""
tools/make_fig_qualitative.py
=============================
Figure 3 of the article: qualitative severity maps on three RescueNet TEST frames.

    python tools/make_fig_qualitative.py                 # figure + notes + contact sheet
    python tools/make_fig_qualitative.py --frames 10807 11203 12001   # try other frames

Columns: (a) input frame, (b) ground truth, (c) J/N seed 1, (d) F/O seed 1,
(e) input frame with the F/O area-based building counts per level and their 95%
intervals next to the ground-truth counts.

Every labelled building carries an id (B1, B2, ... per frame, the same in columns b-d)
so that the text can refer to it. Column (b) writes "id: ground-truth level" (0 intact
... 3 destroyed); columns (c), (d) write "id: damage score", the mean over the building's
pixels predicted as building of the expected level E[y] = sum_k k q_k (Eq. "expected" of
the paper, uncalibrated, T = 1; for J/N q is the softmax over its four building logits).
A dash means that less than half of the footprint is segmented as building.
--no-labels gives the maps without ids and scores.

Nothing is trained, fitted or scored here:
  * checkpoints: round-2 whole-frame runs (code hash 16b2b23c429b), best.pt of
    runs/segformer_j6none_s1 (J/N) and runs/segformer_f3ord_s1 (F/O);
  * decoding: the functions evaluate.py uses (losses/corn.py). Severity is drawn on
    PREDICTED building pixels (the deployed map): J/N = argmax over its four
    building logits, F/O = CORN rank decoding; road as predicted;
  * counts: sum of the temperature-scaled level distribution over predicted building
    pixels / mean training footprint (paper/data/footprints.json), temperature from
    paper/data/calib_r2/temperatures.json, interval +-1.96 sqrt(phi max(N,1)) with the
    frozen phi_area of paper/data/calib_r2/impact_calib.json (both fitted on validation);
  * frames are chosen from the GROUND TRUTH only (see eligible()), never from a score.
    No test metric is computed. If the stored per-frame arrays of the single test
    evaluation exist (figures/r2/test_T), the counts drawn here are checked against them.

Outputs: paper/fig3_qualitative.{pdf,png}, paper/fig3_notes.md,
figures/qualitative_candidates.png (12 candidate frames, 4 per damage profile).
--examples N writes N single-frame figures and notes to paper/fig3_examples/ instead.

Later additions: maps are drawn over the colour frame; column (e) is a small chart (per level:
F/O estimate, 95% interval, true count); --dataset crasar draws the same figure on
CRASAR-U-DROIDs test tiles (paper/fig4_crasar_*), with both RescueNet-trained models
applied unchanged and no metric computed.
"""
from __future__ import annotations
import argparse, json, os, sys
from glob import glob
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data.dataset import (RescueNet, find_split, remap, NUM_LEVELS,  # noqa: E402
                          SEMANTIC_TO_LEVEL, MEAN, STD)

Image.MAX_IMAGE_PIXELS = None

# ---- fixed choices ------------------------------------------------------------
CODE_HASH = "16b2b23c429b"                       # round 2, whole frame
RUNS = {"J/N": "segformer_j6none_s1", "F/O": "segformer_f3ord_s1"}
CALIB = os.path.join(ROOT, "paper", "data", "calib_r2")
STORED = os.path.join(ROOT, "figures", "r2", "test_T")      # single test evaluation
SPLIT = "test"
SEED = 0                                         # candidate draw (ground truth only)
N_CAND = 4                                       # candidates per profile on the sheet
# One frame per profile, in the order of PROFILES: the first candidate the seeded draw
# gives for each profile. Swap an id for any other on figures/qualitative_candidates.png.
FRAMES = ["11585", "11683", "10808"]
PROFILES = ["mostly intact / minor", "mixed", "mostly major / destroyed"]

# Second dataset (--dataset crasar): CRASAR-U-DROIDs test orthomosaics, cut by
# tools/crasar_prepare.py into 2000 x 1500 tiles at 4 cm (the ground footprint of
# a RescueNet frame). The models are applied as trained on RescueNet; nothing is fitted.
CRASAR_TILES = os.path.join(ROOT, "crasar", "tiles")
CRASAR_EXCLUDE = ["Hurricane Michael"]           # the event and town of RescueNet's training frames
CRASAR_MAX_GSD = 0.05                            # m; coarser orthomosaics show 3x more ground per tile
CRASAR_FRAMES = ["20211214-Mayfield/54_19", "20211214-Mayfield/55_35", "20211214-Mayfield/32_47"]                               # filled from the seeded draw, as FRAMES

MIN_PX = 16                                      # building region size, as utils/impact.py
LEVELS = ["intact", "minor", "major", "destroyed"]
LEVEL_COLORS = ["#2ca25f", "#ffd92f", "#f58518", "#d62728"]   # green, yellow, orange, red
ROAD_COLOR, ROAD_ALPHA, BLDG_ALPHA = "#d9d9d9", 0.35, 0.55
WIDTH_IN, GAP_IN, DPI = 7.0, 0.03, 300

for _f in glob("/usr/share/fonts/urw-base35/NimbusSans-*.otf"):
    font_manager.fontManager.addfont(_f)
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8, "pdf.fonttype": 42, "savefig.dpi": DPI})


def rgb(c):
    return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


# ---- ground truth: building regions and frame eligibility ---------------------------
def gt_buildings(sem):
    """Regions as in utils/impact.py: connected components of the GT building mask
    (>= MIN_PX), each with its majority level. -> label map, list of records."""
    bm = np.isin(sem, list(SEMANTIC_TO_LEVEL))
    lab, n = ndimage.label(bm)
    recs = []
    if n == 0:
        return lab, recs
    H, W = sem.shape
    lvl = np.where(bm, sem - 1, 0)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    votes = np.bincount(lab.ravel() * NUM_LEVELS + lvl.ravel(),
                        minlength=(n + 1) * NUM_LEVELS).reshape(n + 1, NUM_LEVELS)
    com = ndimage.center_of_mass(bm, lab, range(1, n + 1))
    for r, sl in enumerate(ndimage.find_objects(lab), 1):
        if sizes[r] < MIN_PX:
            continue
        border = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W
        recs.append({"id": r, "level": int(votes[r].argmax()), "px": int(sizes[r]),
                     "border": bool(border), "cy": com[r - 1][0] / H, "cx": com[r - 1][1] / W})
    return lab, recs


def load_gt(args):
    """Label of one frame at the evaluation size (nearest, as the dataset does)."""
    lbl_path, hw = args
    raw = np.asarray(Image.open(lbl_path).resize((hw[1], hw[0]), Image.NEAREST)).astype(np.int64)
    sem = remap(raw)[0]
    _, recs = gt_buildings(sem)
    counts = np.bincount([r["level"] for r in recs], minlength=NUM_LEVELS).tolist()
    px = sum(r["px"] for r in recs)
    return {"counts": counts,
            "border_share": (sum(r["px"] for r in recs if r["border"]) / px) if px else 1.0}


def profile_of(st):
    """Eligibility and damage profile, from the ground truth only."""
    c = np.array(st["counts"]); n = int(c.sum())
    if n < 4 or int((c > 0).sum()) < 3 or st["border_share"] > 0.5:
        return None                       # too few buildings / levels, or border-dominated
    low = (c[0] + c[1]) / n               # share of intact + minor buildings
    if low >= 0.65:
        return 0
    if low <= 0.35:
        return 2
    return 1 if 0.4 <= low <= 0.6 else None


def candidates(ds):
    cache = os.path.join(ROOT, "figures", "qualitative_gt_stats.json")
    stems = [os.path.splitext(os.path.basename(f))[0] for f in ds.files]
    if os.path.exists(cache):
        stats = json.load(open(cache))
    else:
        with Pool(8) as pool:
            res = pool.map(load_gt, [(ds._mask_of(f), ds.eval_hw) for f in ds.files], chunksize=8)
        stats = dict(zip(stems, res))
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        json.dump(stats, open(cache, "w"))
    rng = np.random.default_rng(SEED)
    out = []
    for p in range(3):
        pool_p = sorted(s for s in stems if profile_of(stats[s]) == p)
        rng.shuffle(pool_p)
        print(f"profile '{PROFILES[p]}': {len(pool_p)} eligible frames; "
              f"candidates {pool_p[:N_CAND]}")
        out.append(pool_p[:N_CAND])
    return out, stats


# ---- CRASAR-U-DROIDs tiles ---------------------------------------------------------
class Crasar:
    """Tiles and building polygons. A building is one annotated polygon (levels 0-3;
    'un-classified' and 'obscured' polygons are left out). Polygons stored with a
    neighbouring tile are shifted into the tile shown (tiles overlap by half)."""
    HW, TILE = (768, 1024), (1500, 2000)

    def __init__(self, root):
        self.root, self.tiles, self.meta = root, {}, {}
        for f in sorted(glob(os.path.join(root, "*", "buildings.json"))):
            m = json.load(open(f))
            if m["disaster"] in CRASAR_EXCLUDE or m["tile_gsd"] > CRASAR_MAX_GSD:
                continue
            by = {}
            for b in m["buildings"]:
                by.setdefault(b["tile"], []).append(b)
            for t, bs in by.items():
                r, c = map(int, t.split("_"))
                polys = []
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        for b in by.get(f"{r + dr}_{c + dc}", []):
                            if b["level"] >= 0:
                                q = np.asarray(b["polygon"]) + [dc * self.TILE[1] / 2, dr * self.TILE[0] / 2]
                                polys.append((q, b["level"]))
                st = f"{m['ortho']}/{t}"
                self.tiles[st] = polys
                self.meta[st] = {"disaster": m["disaster"], "tile_valid": bs[0]["tile_valid"]}

    def gt(self, st):
        from PIL import ImageDraw
        H, W = self.HW
        k = W / self.TILE[1]
        labim = Image.new("I", (W, H), 0)
        d = ImageDraw.Draw(labim)
        for n, (q, _) in enumerate(self.tiles[st], 1):
            d.polygon([tuple(v) for v in (q * k).tolist()], fill=n)
        lab = np.asarray(labim).astype(np.int64)
        sem = np.zeros((H, W), np.int64)
        recs = []
        for n, (q, lv) in enumerate(self.tiles[st], 1):
            m = lab == n
            px = int(m.sum())
            if px < MIN_PX:
                lab[m] = 0
                continue
            sem[m] = lv + 1
            ys, xs = np.nonzero(m)
            border = ys.min() == 0 or xs.min() == 0 or ys.max() == H - 1 or xs.max() == W - 1
            recs.append({"id": n, "level": int(lv), "px": px, "border": bool(border),
                         "cy": ys.mean() / H, "cx": xs.mean() / W})
        return sem, lab, recs

    def get(self, st):
        import torch
        H, W = self.HW
        o, t = st.split("/")
        im = Image.open(os.path.join(self.root, o, t + ".jpg")).convert("RGB")
        assert im.size == (self.TILE[1], self.TILE[0]), im.size
        img = np.asarray(im.resize((W, H), Image.BILINEAR), np.float32) / 255
        sem, lab, recs = self.gt(st)
        item = {"image": torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1).copy()),
                "semantic": torch.from_numpy(sem)}
        return item, img, lab, recs

    def candidates(self):
        stats = {}
        for st in self.tiles:
            if self.meta[st]["tile_valid"] < 0.9:        # tile partly outside the orthomosaic
                continue
            _, _, recs = self.gt(st)
            px = sum(r["px"] for r in recs)
            stats[st] = {"counts": np.bincount([r["level"] for r in recs],
                                               minlength=NUM_LEVELS).tolist(),
                         "border_share": (sum(r["px"] for r in recs if r["border"]) / px) if px else 1.0}
        rng = np.random.default_rng(SEED)
        out = []
        for p in range(3):
            pool_p = sorted(s for s in stats if profile_of(stats[s]) == p)
            rng.shuffle(pool_p)
            print(f"profile '{PROFILES[p]}': {len(pool_p)} eligible tiles; candidates {pool_p[:N_CAND]}")
            out.append(pool_p[:N_CAND])
        return out, stats


# ---- rendering helpers ------------------------------------------------------------
def frame(ds, stem):
    i = [os.path.splitext(os.path.basename(f))[0] for f in ds.files].index(stem)
    item = ds[i]
    img = np.clip(item["image"].numpy().transpose(1, 2, 0) * STD + MEAN, 0, 1)
    return item, img


def overlay(img, comp):
    """comp: 0 none, 1-4 building level + 1, 5 road. Original colour image underneath."""
    g = img.astype(np.float32)
    out = g.copy()
    for k in range(NUM_LEVELS):
        m = comp == k + 1
        out[m] = (1 - BLDG_ALPHA) * g[m] + BLDG_ALPHA * rgb(LEVEL_COLORS[k]) / 255
    m = comp == 5
    out[m] = (1 - ROAD_ALPHA) * g[m] + ROAD_ALPHA * rgb(ROAD_COLOR) / 255
    return np.clip(out, 0, 1)


def legend_handles():
    return [Patch(fc=c, ec="none", alpha=BLDG_ALPHA, label=f"{l} ({k})")
            for k, (c, l) in enumerate(zip(LEVEL_COLORS, LEVELS))] + \
           [Patch(fc=ROAD_COLOR, ec="#999999", lw=0.4, label="road")]


def count_handles():
    return [Line2D([], [], marker="o", ms=4, mfc="#bbbbbb", mec="black", mew=0.5, color="#555555",
                   lw=1.2, label="F/O estimated count with 95% interval"),
            Line2D([], [], marker="D", ms=3.2, mfc="black", mec="black", lw=0,
                   label="true count")]


def counts_panel(ax, row, xmax):
    """Column (e): per level, the F/O estimate (dot), its 95% interval (bar) and the true
    count (black diamond) on one count axis."""
    ax.set_facecolor("white")
    for k in range(NUM_LEVELS):
        y = NUM_LEVELS - 1 - k
        ax.plot([row["lo"][k], row["hi"][k]], [y, y], color="#555555", lw=1.2,
                solid_capstyle="butt", zorder=2)
        ax.plot(row["est"][k], y, "o", ms=4.5, mfc=LEVEL_COLORS[k], mec="black", mew=0.5, zorder=3)
        ax.plot(row["gt"][k], y, "D", ms=3.2, mfc="black", mec="black", zorder=4)
    ax.set_yticks(range(NUM_LEVELS)); ax.set_yticklabels(LEVELS[::-1], fontsize=6)
    ax.set_ylim(-0.6, NUM_LEVELS - 0.4); ax.set_xlim(-0.35, xmax)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.tick_params(axis="x", labelsize=6, length=2, width=0.4, pad=1.5)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.grid(axis="x", color="#e3e3e3", lw=0.4); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.4)
    ax.set_xlabel("buildings", fontsize=6, labelpad=1)


def contact_sheet(get, cands, stats, path, what="test frames"):
    fig, ax = plt.subplots(3, N_CAND, figsize=(WIDTH_IN, 0.75 * WIDTH_IN / N_CAND * 3 + 0.9))
    for p in range(3):
        for j in range(N_CAND):
            a = ax[p, j]; a.axis("off")
            if j >= len(cands[p]):
                continue
            item, img, _, _ = get(cands[p][j])
            sem = item["semantic"].numpy()
            a.imshow(overlay(img, sem))
            a.set_title(f"{cands[p][j].split('-')[-1]}   " + " / ".join(map(str, stats[cands[p][j]]["counts"])),
                        fontsize=7, pad=2)
        ax[p, 0].text(-0.03, 0.5, PROFILES[p], transform=ax[p, 0].transAxes, rotation=90,
                      ha="right", va="center", fontsize=7)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, fontsize=7)
    fig.suptitle(f"Candidate {what}: ground truth; title = frame id and labelled buildings "
                 "intact / minor / major / destroyed", fontsize=7, y=0.995)
    fig.subplots_adjust(left=0.03, right=0.995, top=0.93, bottom=0.06, wspace=0.03, hspace=0.16)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200); plt.close(fig)
    print("saved", path)


# ---- models -------------------------------------------------------------------
def load_model(run, dev):
    import torch
    from models.net import build_from_ckpt
    path = os.path.join(ROOT, "runs", run, "best.pt")
    assert "runs_legacy_invalid" not in path
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("code_hash") != CODE_HASH:
        raise RuntimeError(f"{path}: code hash {ck.get('code_hash')} is not {CODE_HASH}")
    m = build_from_ckpt(ck); m.load_state_dict(ck["model"]); m.eval()
    return m.to(dev), ck


def predict(model, ck, item, T, dev):
    """Deployed map, predicted building mask and level distribution, as evaluate.py."""
    import torch
    from losses.corn import level_from_output, level_probs, building_from_output
    with torch.no_grad():
        x = item["image"][None].to(dev)
        out = model(x)
        for k, v in out.items():
            if v is not None and not torch.isfinite(v).all():
                raise RuntimeError(f"non-finite '{k}' output")
        lvl = level_from_output(out, SEMANTIC_TO_LEVEL, NUM_LEVELS)[0].cpu().numpy()
        pb = building_from_output(out)[0].cpu().numpy()
        probs = level_probs(out, SEMANTIC_TO_LEVEL, NUM_LEVELS, T)[0].cpu().numpy()
        q1 = level_probs(out, SEMANTIC_TO_LEVEL, NUM_LEVELS, 1.0)[0].cpu().numpy()
        sev = (q1 * np.arange(NUM_LEVELS)[:, None, None]).sum(0)      # expected level, T = 1
        sem = out["semantic"].argmax(1)[0].cpu().numpy()
    road = sem == (2 if out["semantic"].shape[1] == 3 else 5)
    comp = np.where(pb, lvl + 1, np.where(road, 5, 0))
    return comp, pb, lvl, probs, sev


def per_building(lab, recs, pb, lvl, sev):
    """For each labelled building: (level shown on it, damage score), i.e. the majority of
    the decoded level and the mean expected level over its pixels predicted as building;
    (None, None) if less than half of it is segmented."""
    lv, sc = [], []
    for r in recs:
        seg = (lab == r["id"]) & pb
        if seg.sum() < 0.5 * r["px"]:
            lv.append(None); sc.append(None)
        else:
            lv.append(int(np.bincount(lvl[seg], minlength=NUM_LEVELS).argmax()))
            sc.append(float(sev[seg].mean()))
    return lv, sc


def label_buildings(ax, recs, values):
    """Write 'id: value' at the centroid of each labelled building."""
    for r, v in zip(recs, values):
        ax.text(float(np.clip(r["cx"], 0.09, 0.91)), 1 - float(np.clip(r["cy"], 0.06, 0.94)),
                f"{r['n']}: {v}", transform=ax.transAxes, fontsize=6, weight="bold",
                ha="center", va="center", zorder=5, color="black",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))


def where(r):
    v = "upper" if r["cy"] < 1 / 3 else ("lower" if r["cy"] > 2 / 3 else "middle")
    h = "left" if r["cx"] < 1 / 3 else ("right" if r["cx"] > 2 / 3 else "centre")
    return "centre" if (v, h) == ("middle", "centre") else f"{v} {h}"


def describe(tag, recs, pred):
    n = len(recs)
    ok = sum(p == r["level"] for r, p in zip(recs, pred))
    off1 = [(r, p) for r, p in zip(recs, pred) if p is not None and abs(p - r["level"]) == 1]
    off2 = [(r, p) for r, p in zip(recs, pred) if p is not None and abs(p - r["level"]) >= 2]
    miss = [r for r, p in zip(recs, pred) if p is None]
    s = f"{tag} shows the ground-truth level on {ok} of the {n} labelled buildings"
    lst = lambda xs: "; ".join(f"B{r['n']}, {LEVELS[r['level']]} shown as {LEVELS[p]}" for r, p in xs)
    if off1:
        s += f"; {len(off1)} one level off ({lst(off1)})"
    if off2:
        s += f"; {len(off2)} two or more levels off ({lst(off2)})"
    if miss:
        s += (f"; {len(miss)} with less than half of the footprint segmented as building ("
              + "; ".join(f"B{r['n']}, {LEVELS[r['level']]}" for r in miss) + ")")
    return s + "."


# ---- main ----------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(ROOT, "rescue"))
    p.add_argument("--dataset", choices=["rescuenet", "crasar"], default="rescuenet")
    p.add_argument("--crasar", default=CRASAR_TILES, help="CRASAR-U-DROIDs tiles folder")
    p.add_argument("--frames", nargs="+", default=None, help="override FRAMES (test ids)")
    p.add_argument("--examples", type=int, default=0,
                   help="N single-frame example figures in paper/fig3_examples/, frames taken "
                        "from the seeded candidates of the three profiles in turn")
    p.add_argument("--device", default="cpu",
                   help="cpu (default: six forward passes, and login GPUs are shared) or cuda")
    p.add_argument("--no-labels", action="store_true",
                   help="maps without building ids and damage scores")
    p.add_argument("--no-sheet", action="store_true", help="skip the candidate contact sheet")
    p.add_argument("--sheet-only", action="store_true", help="only list / draw the candidates")
    a = p.parse_args()

    crasar = a.dataset == "crasar"
    if crasar:
        src = Crasar(a.crasar)
        get, ds = src.get, None
        cands, stats = src.candidates()
        tag, default, what = "fig4_crasar", CRASAR_FRAMES, "CRASAR-U-DROIDs tiles"
        sheet = "qualitative_candidates_crasar.png"
    else:
        i_d, l_d = find_split(a.data, SPLIT)
        ds = RescueNet(i_d, l_d, "eval", eval_size=1024)
        assert ds.eval_hw == (768, 1024), ds.eval_hw
        cands, stats = candidates(ds)

        def get(st):
            item, img = frame(ds, st)
            lab, recs = gt_buildings(item["semantic"].numpy())
            return item, img, lab, recs
        tag, default, what = "fig3", FRAMES, "test frames"
        sheet = "qualitative_candidates.png"
    if not a.no_sheet:
        contact_sheet(get, cands, stats, os.path.join(ROOT, "figures", sheet), what)
    if a.sheet_only:
        return
    stems = a.frames or default or [c[0] for c in cands]
    if a.examples:
        order = [(c[j], PROFILES[p]) for j in range(N_CAND) for p, c in enumerate(cands)
                 if j < len(c)][:a.examples]
        stems, ex_prof = [s for s, _ in order], [q for _, q in order]
        ex_dir = os.path.join(ROOT, "paper", f"{tag}_examples"); os.makedirs(ex_dir, exist_ok=True)

    import torch
    dev = torch.device(a.device)
    temps = json.load(open(os.path.join(CALIB, "temperatures.json")))
    phi = json.load(open(os.path.join(CALIB, "impact_calib.json")))[RUNS["F/O"]]["phi_area"]
    fp = json.load(open(os.path.join(ROOT, "paper", "data", "footprints.json")))
    assert fp["eval_hw"] == [768, 1024]
    foot = np.asarray(fp["mean_area_px"])
    models = {k: load_model(r, dev) for k, r in RUNS.items()}
    stored = os.path.join(STORED, f"{SPLIT}_perimage_{RUNS['F/O']}.npz")
    stored = np.load(stored) if os.path.exists(stored) and not crasar else None

    rows = []
    for st in stems:
        item, img, lab, recs = get(st)
        sem = item["semantic"].numpy()
        for n, r in enumerate(recs, 1):
            r["n"] = n                            # building id within the frame (B1, B2, ...)
        gt = np.bincount([r["level"] for r in recs], minlength=NUM_LEVELS)
        row = {"stem": st, "img": img, "gt_map": sem, "recs": recs, "gt": gt}
        for k, (m, ck) in models.items():
            comp, pb, lvl, probs, sev = predict(m, ck, item, temps[RUNS[k]], dev)
            blv, bsc = per_building(lab, recs, pb, lvl, sev)
            row[k] = {"map": comp, "bldg": blv, "score": bsc}
            if k == "F/O":
                area = probs[:, pb].sum(1)
                est = area / foot
                half = 1.96 * np.sqrt(phi * np.maximum(est, 1.0))
                row.update(est=est, lo=np.maximum(est - half, 0), hi=est + half)
                if stored is not None:          # same numbers as the single test evaluation
                    j = list(stored["files"]).index(os.path.basename(ds.files[
                        [os.path.splitext(os.path.basename(f))[0] for f in ds.files].index(st)]))
                    assert np.array_equal(stored["gt_counts"][j], gt), (st, "GT counts")
                    assert np.allclose(stored["area_probs"][j], area, rtol=2e-3, atol=2.0), \
                        (st, stored["area_probs"][j], area)
        rows.append(row)
    print("counts check against the stored test evaluation:",
          "passed" if stored is not None else "skipped (no stored arrays)")

    def render(rows, base, profiles):
        # ---- figure ----
        titles = ["(a) UAV frame", "(b) ground truth", "(c) J/N", "(d) F/O", "(e) F/O building counts"]
        xmax = max(max(r["hi"].max(), r["gt"].max()) for r in rows) + 0.6
        if not a.no_labels:
            titles[1:4] = ["(b) ground truth (id: level)", "(c) J/N (id: score)", "(d) F/O (id: score)"]
        nr, nc = len(rows), 5
        pw = (WIDTH_IN - (nc - 1) * GAP_IN) / nc
        ph = pw * 768 / 1024
        top, bot = 0.19, 0.44
        Hin = top + nr * ph + (nr - 1) * GAP_IN + bot
        fig = plt.figure(figsize=(WIDTH_IN, Hin))
        for i, row in enumerate(rows):
            panels = [row["img"], overlay(row["img"], row["gt_map"]),
                      overlay(row["img"], row["J/N"]["map"]), overlay(row["img"], row["F/O"]["map"])]
            y0 = Hin - top - (i + 1) * ph - i * GAP_IN
            for j, im in enumerate(panels):
                ax = fig.add_axes([j * (pw + GAP_IN) / WIDTH_IN, y0 / Hin, pw / WIDTH_IN, ph / Hin])
                ax.imshow(im, interpolation="antialiased"); ax.axis("off")
                if i == 0:
                    ax.set_title(titles[j], fontsize=8, pad=3)
                if not a.no_labels and j == 1:
                    label_buildings(ax, row["recs"], [r["level"] for r in row["recs"]])
                if not a.no_labels and j in (2, 3):
                    label_buildings(ax, row["recs"], ["\u2013" if v is None else f"{v:.1f}"
                                                      for v in row[("J/N", "F/O")[j - 2]]["score"]])
            # (e): counts chart on a white panel, inset to leave room for its labels
            x0 = 4 * (pw + GAP_IN)
            ax = fig.add_axes([(x0 + 0.33 * pw) / WIDTH_IN, (y0 + 0.27 * ph) / Hin,
                               0.63 * pw / WIDTH_IN, 0.68 * ph / Hin])
            counts_panel(ax, row, xmax)
            if i == 0:
                fig.text((x0 + pw / 2) / WIDTH_IN, (y0 + ph) / Hin + 1.2 / 72 / Hin, titles[4],
                         fontsize=8, ha="center", va="bottom")
        fig.legend(handles=count_handles(), loc="lower center", ncol=2, frameon=False, fontsize=8,
                   handlelength=1.6, columnspacing=1.6, bbox_to_anchor=(0.5, 0.0),
                   borderaxespad=0.15)
        fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, fontsize=8,
                   handlelength=1.2, columnspacing=1.6,
                   bbox_to_anchor=(0.5, 0.17 / Hin), borderaxespad=0.15)
        for ext in ("pdf", "png"):
            out = f"{base}_qualitative.{ext}"
            fig.savefig(out, dpi=DPI, facecolor="white"); print("saved", out)
        plt.close(fig)

        # ---- notes ----
        L = ["# Figure 3: qualitative severity maps (notes)", "",
             "Generated by `tools/make_fig_qualitative.py`; do not edit by hand.", "",
             ("- Data: CRASAR-U-DROIDs, test orthomosaics, cut into 2000 x 1500 tiles at 4 cm "
              "(`tools/crasar_prepare.py`), shown at 1024 x 768. Excluded: "
              f"{', '.join(CRASAR_EXCLUDE)} (the event of the RescueNet frames). Both models were trained "
              "on RescueNet only and are applied unchanged; the temperature, phi and the mean footprint "
              "come from RescueNet and were not checked on this dataset. No metric was computed on it."
              if crasar else
              f"- Data: RescueNet, split {SPLIT}; real UAV frames, none simulated. Frames shown at "
              "1024 x 768, the model input size."),
             f"- Frame ids (rows, top to bottom): {', '.join(r['stem'] for r in rows)}.",
             "- Frames chosen from the ground truth only: at least 4 labelled buildings, at least 3 "
             "damage levels, at most half of the building pixels in regions touching the frame "
             f"border; frames taken per damage profile in the order of a seeded draw (seed {SEED}). "
             "No test score was used or computed.",
             f"- Checkpoints (code hash {CODE_HASH}): J/N `runs/{RUNS['J/N']}/best.pt` "
             f"(epoch {models['J/N'][1]['epoch']}), F/O `runs/{RUNS['F/O']}/best.pt` "
             f"(epoch {models['F/O'][1]['epoch']}).",
             "- Maps (c), (d): severity on predicted building pixels; J/N argmax over its four "
             "building logits, F/O CORN rank decoding; road as predicted.",
             f"- Counts (e): F/O area-based estimator, temperature {temps[RUNS['F/O']]} and "
             f"phi {phi:.4f}, both fitted on validation and frozen "
             "(`paper/data/calib_r2/`); interval = estimate +- 1.96 sqrt(phi max(estimate, 1)), "
             "lower end cut at 0.",
             ("- A labelled building is one annotated polygon with a damage level; polygons marked "
              "un-classified or obscured are not drawn or counted. The dataset has no road labels. The level"
              if crasar else
              "- A labelled building is a connected region of the ground-truth building mask with its "
              "majority level (adjoining buildings form one region). The level")
             + " \"shown\" on it is the "
             "majority of the decoded level over its pixels predicted as building.",
             "- Building ids (B1, B2, ...) are per frame and are the numbers written on the maps. "
             "Column (b) writes the ground-truth level (0 intact, 1 minor, 2 major, 3 destroyed). "
             "Columns (c), (d) write the damage score: the mean, over the building's pixels predicted "
             "as building, of the expected level sum_k k q_k (uncalibrated, T = 1; J/N: softmax over "
             "its four building logits; F/O: CORN). A dash: less than half of the footprint is "
             "segmented as building.", ""]
        for row, prof in zip(rows, profiles or [None] * len(rows)):
            g = row["gt"]
            L += [f"## Frame {row['stem']}" + (f" ({prof})" if prof else "")
                  + (f", {src.meta[row['stem']]['disaster']}" if crasar else ""), "",
                  f"Ground truth: {len(row['recs'])} labelled buildings: "
                  + ", ".join(f"{g[k]} {LEVELS[k]}" for k in range(NUM_LEVELS)) + ". "
                  + describe("J/N", row["recs"], row["J/N"]["bldg"]) + " "
                  + describe("F/O", row["recs"], row["F/O"]["bldg"])]
            inside = [row["lo"][k] <= g[k] <= row["hi"][k] for k in range(NUM_LEVELS)]
            s = "F/O counts against the ground truth: " + "; ".join(
                f"{LEVELS[k]} {row['est'][k]:.1f} [{row['lo'][k]:.1f}, {row['hi'][k]:.1f}] vs {g[k]}"
                for k in range(NUM_LEVELS))
            s += (". The ground-truth count lies inside the interval for all four levels."
                  if all(inside) else ". The ground-truth count lies outside the interval for "
                  + ", ".join(LEVELS[k] for k in range(NUM_LEVELS) if not inside[k]) + ".")
            L += [s, "", "| id | position | ground truth | J/N level | J/N score | F/O level | F/O score |",
                  "|---|---|---|---|---|---|---|"]
            f = lambda v, fmt: "not segmented" if v is None else fmt(v)
            for q, r in enumerate(row["recs"]):
                L.append(f"| B{r['n']} | {where(r)} | {LEVELS[r['level']]} ({r['level']}) | "
                         + " | ".join(f(row[k][c][q], g) for k in ("J/N", "F/O")
                                      for c, g in (("bldg", lambda v: LEVELS[v]),
                                                   ("score", lambda v: f"{v:.2f}"))) + " |")
            L.append("")
        out = f"{base}_notes.md"
        open(out, "w").write("\n".join(L)); print("saved", out)

    if a.examples:                              # one single-row figure per example frame
        for n, row in enumerate(rows, 1):
            render([row], os.path.join(ex_dir, f'ex{n:02d}_{row["stem"].replace("/", "_")}'),
                   [ex_prof[n - 1]])
    else:
        render(rows, os.path.join(ROOT, 'paper', tag), None if a.frames else PROFILES)


if __name__ == "__main__":
    main()
