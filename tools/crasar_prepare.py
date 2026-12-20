"""CRASAR-U-DROIDs (drone orthomosaics of the TEST split) as a second real test set. Never used for training.

  python tools/crasar_prepare.py            # every orthomosaic of test/imagery/UAS, one at a time
  python tools/crasar_prepare.py --only 20230830-SteinhatcheeRiver

For each orthomosaic: download the GeoTIFF to crasar/tmp, cut tiles, delete the GeoTIFF (the 12 files are 66 GB).
Resumable: an orthomosaic whose crasar/tiles/<name>/done exists is skipped.

Tiles: 1500 x 2000 pixels at the target GSD of 0.04 m, i.e. the ground
footprint of a RescueNet image (60 x 80 m); an orthomosaic coarser than the target is not upsampled. Grid with 50% overlap.
Each labeled building goes to ONE tile, the one whose center is nearest to the building's centroid, and only tiles with at
least one building are written. Building polygons are moved by the nearest alignment adjustment of the dataset first.

Written: crasar/tiles/<ortho>/<row>_<col>.jpg and one buildings.json per orthomosaic (tile, polygon in tile pixels,
label, share of the footprint with image data), and crasar/summary.csv.
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from huggingface_hub import hf_hub_download
from rasterio.enums import Resampling
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
REPO, SPLIT = "CRASAR/CRASAR-U-DROIDs", "test"
OUT = ROOT / "crasar"
CFG = {"scene_size": [1500, 2000], "target_gsd": 0.04}   # tile height, width (px); metres per pixel
DISASTER = {"MussettBayouFire": "Mussett Bayou Fire", "MexicoBeach": "Hurricane Michael", "Candle-Factory": "Mayfield Tornado", "Mayfield": "Mayfield Tornado",
            "Russelville": "Mayfield Tornado", "Steinhatchee": "Hurricane Idalia"}
LEVEL = {"no damage": 0, "minor damage": 1, "major damage": 2, "destroyed": 3}


def get(rel, into):
    return Path(hf_hub_download(REPO, rel, repo_type="dataset", local_dir=str(into)))


def gsd(ds):
    """Ground size of a pixel in meters (x, y)."""
    rx, ry = abs(ds.transform.a), abs(ds.transform.e)
    if ds.crs and ds.crs.is_geographic:
        lat = (ds.bounds.top + ds.bounds.bottom) / 2
        return rx * 111320.0 * np.cos(np.radians(lat)), ry * 110540.0
    f = ds.crs.linear_units_factor[1] if ds.crs else 1.0
    return rx * f, ry * f


def one(name, cfg):
    d = OUT / "tiles" / name
    if (d / "done").is_file():
        return
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    ann = OUT / "annotations"
    bda = json.loads(get(f"{SPLIT}/annotations/UAS/building_damage_assessment/{name}.geo.tif.json", ann).read_text())
    adj = np.array(json.loads(get(f"{SPLIT}/annotations/UAS/building_alignment_adjustments/{name}.geo.tif.json", ann).read_text()), np.float64).reshape(-1, 2, 2)
    tif = get(f"{SPLIT}/imagery/UAS/{name}.geo.tif", OUT / "tmp")
    th, tw = cfg["scene_size"]
    with rasterio.open(tif) as ds:
        gx, gy = gsd(ds)
        g = float(np.sqrt(gx * gy))
        s = max(cfg["target_gsd"] / g, 1.0)                      # native pixels per tile pixel; never upsampled
        nw, nh = int(round(tw * s)), int(round(th * s))         # tile size in native pixels
        print(f"{name}: {ds.width} x {ds.height}, {ds.count} bands, GSD {gx:.4f} x {gy:.4f} m, tile {nw} x {nh} native pixels, {len(bda)} polygons, {len(adj)} adjustments", flush=True)
        builds = []
        for b in bda:
            p = np.array([[q["x"], q["y"]] for q in b["pixels"]], np.float64)
            if len(adj):
                k = np.argmin(((adj[:, 0] - p.mean(0)) ** 2).sum(1))
                p = p + (adj[k, 1] - adj[k, 0])
            builds.append((b, p))
        sx, sy = nw // 2, nh // 2
        tiles = {}
        for b, p in builds:
            c = p.mean(0)
            col = int(np.clip(round(c[0] / sx - 1), 0, max((ds.width - nw + sx - 1) // sx, 0)))
            row = int(np.clip(round(c[1] / sy - 1), 0, max((ds.height - nh + sy - 1) // sy, 0)))
            tiles.setdefault((row, col), []).append((b, p))
        rows = []
        for (row, col), members in sorted(tiles.items()):
            win = Window(col * sx, row * sy, nw, nh)
            img = ds.read(indexes=[1, 2, 3] if ds.count >= 3 else [1, 1, 1], window=win, out_shape=(3, th, tw), boundless=True, fill_value=0,
                          resampling=Resampling.average if s > 1 else Resampling.nearest)
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            mask = ds.read_masks(1, window=win, out_shape=(th, tw), boundless=True, resampling=Resampling.nearest) > 0
            mask &= img.any(0)
            for b, p in members:
                q = (p - [col * sx, row * sy]) / s
                m = np.zeros((th, tw), np.uint8)
                cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
                area = int(m.sum())
                inside = bool((q[:, 0].min() >= 0) and (q[:, 1].min() >= 0) and (q[:, 0].max() <= tw) and (q[:, 1].max() <= th))
                rows.append(dict(ortho=name, tile=f"{row}_{col}", view_id=b["view_id"], building_id=b["building_id"], label=b["label"], level=LEVEL.get(b["label"], -1),
                                 source=b["source"], polygon=np.round(q, 1).tolist(), area_px=area, valid=round(float(mask[m > 0].mean()), 3) if area else 0.0, inside=inside,
                                 tile_valid=round(float(mask.mean()), 3)))
            cv2.imwrite(str(d / f"{row}_{col}.jpg"), cv2.cvtColor(img.transpose(1, 2, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        meta = dict(ortho=name, disaster=next(v for k, v in DISASTER.items() if k in name), width=ds.width, height=ds.height, gsd_x=gx, gsd_y=gy, tile_gsd=g * s,
                    n_tiles=len(tiles), buildings=rows)
    (d / "buildings.json").write_text(json.dumps(meta))
    tif.unlink()
    shutil.rmtree(OUT / "tmp", ignore_errors=True)
    (d / "done").touch()
    print(f"  {len(tiles)} tiles, {len(rows)} buildings", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    cfg = CFG
    from huggingface_hub import HfApi
    files = sorted((s.size, s.rfilename) for s in HfApi().dataset_info(REPO, files_metadata=True).siblings if s.rfilename.startswith(f"{SPLIT}/imagery/UAS/"))
    names = [Path(f).name[:-len(".geo.tif")] for _, f in files]  # smallest first
    for n in names:
        if not a.only or n in a.only:
            one(n, cfg)
    rows = []
    for n in names:
        f = OUT / "tiles" / n / "buildings.json"
        if not (f.parent / "done").is_file():
            continue
        m = json.loads(f.read_text())
        b = m["buildings"]
        rows.append(dict(ortho=n, disaster=m["disaster"], width=m["width"], height=m["height"], gsd_m=round(float(np.sqrt(m["gsd_x"] * m["gsd_y"])), 4), tile_gsd_m=round(m["tile_gsd"], 4),
                         n_tiles=m["n_tiles"], n_buildings=len(b), **{f"n_{k.replace(' ', '_')}": sum(x["label"] == k for x in b) for k in list(LEVEL) + ["un-classified", "obscured"]},
                         n_low_valid=sum(x["valid"] < 0.9 for x in b), n_not_inside=sum(not x["inside"] for x in b)))
    if rows:
        with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} orthomosaics, {sum(r['n_tiles'] for r in rows)} tiles, {sum(r['n_buildings'] for r in rows)} buildings -> {OUT / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
