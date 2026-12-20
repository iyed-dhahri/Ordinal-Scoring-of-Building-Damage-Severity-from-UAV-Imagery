"""
train.py
========
Train one configuration. The ablation is driven entirely by three flags:

    --sem     joint6 | fact3     (6-class semantic head, or bg/building/road only)
    --sev     ordinal | nominal | none   (severity head; none = joint6 flat)
    --head    ordinal | flat     (legacy: = joint6+ordinal / joint6+none)
    --preproc ours | simple | frame   (frame = whole frame + zoom/flip/rot180/photo)
    --focal   1 | 0              (0 = plain cross-entropy)

    python -u train.py --data ./rescue --arch segformer --head ordinal \
        --preproc ours --epochs 100 --batch 4 --out runs/full

Writes to <out>/ : best.pt, last.pt, history.json, curves.png

Numerical safety (a previous run diverged under fp16 and then silently skipped
every step for 90 epochs):
  * encoder LR is 10x lower than decoder/head LR, with linear warm-up;
  * a non-finite loss restores the BatchNorm running stats it just polluted;
  * --max-bad consecutive non-finite steps, or any non-finite weight/buffer at
    the end of an epoch, ABORTS the job with a non-zero exit code;
  * validation runs in fp32 and aborts on non-finite outputs.
"""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys, time, traceback

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import (RescueNet, find_split, NUM_CLASSES, NUM_LEVELS,
                          IGNORE, SEMANTIC_TO_LEVEL)
from models.net import TriageNet, n_params
from losses.corn import Objective, level_from_output, composed_semantic, building_from_output
from utils.metrics import Ordinal, Segmentation
from utils.plots import curves

CONFIG_KEYS = ("arch", "sem", "sev", "seed", "preproc", "focal", "crop", "eval_size", "lam",
               "lr", "head_lr_mult", "batch", "epochs")


class Diverged(RuntimeError):
    pass


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--arch", default="segformer")
    p.add_argument("--head", default=None, choices=["ordinal", "flat"],
                   help="legacy: ordinal = --sem joint6 --sev ordinal; flat = --sev none")
    p.add_argument("--sem", default="joint6", choices=["joint6", "fact3"])
    p.add_argument("--sev", default="ordinal", choices=["ordinal", "nominal", "none"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--preproc", default="ours", choices=["ours", "simple", "frame"])
    p.add_argument("--focal", type=int, default=1, choices=[0, 1],
                   help="1=focal loss, 0=plain CE")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--crop", type=int, default=512)
    p.add_argument("--eval-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=6e-5, help="encoder LR")
    p.add_argument("--head-lr-mult", type=float, default=10.0,
                   help="decoder/refine/heads LR = lr * this")
    p.add_argument("--warmup", type=int, default=1500, help="warm-up steps")
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--val-every", type=int, default=1)
    p.add_argument("--max-bad", type=int, default=20,
                   help="abort after this many consecutive non-finite steps")
    p.add_argument("--out", default="runs/exp")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--single-gpu", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    a = p.parse_args()
    if a.head is not None:
        a.sem, a.sev = "joint6", ("ordinal" if a.head == "ordinal" else "none")
    a.head = {"ordinal": "ordinal", "none": "flat"}.get(a.sev, a.sev)
    return a


def git_rev():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        rev = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], check=True,
                             capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain",
                                "--untracked-files=no"], check=True,
                               capture_output=True, text=True).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"  [warn] could not read git revision: {e}", flush=True)
        return "unknown"


TRAINING_SOURCES = ("train.py", "data/dataset.py", "models/net.py",
                    "losses/corn.py", "utils/metrics.py")


def code_hash():
    """Fingerprint of the files that determine training. Resume is keyed on this,
    not on the git HEAD, so editing docs / launch scripts / evaluation code does
    not orphan a run that is mid-way through a job chain."""
    import hashlib
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha1()
    for f in TRAINING_SOURCES:
        with open(os.path.join(here, f), "rb") as fh:
            h.update(f.encode() + b"\0" + fh.read())
    return h.hexdigest()[:12]


def bn_buffers(model):
    return [b for m in model.modules()
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
            for b in (m.running_mean, m.running_var) if b is not None]


def assert_finite(model, where):
    bad = [n for n, t in list(model.named_parameters()) + list(model.named_buffers())
           if t.is_floating_point() and not torch.isfinite(t).all()]
    if bad:
        raise Diverged(f"non-finite weights/buffers {where}: {bad[:5]}"
                       f"{' ...' if len(bad) > 5 else ''} ({len(bad)} tensors)")


@torch.no_grad()
def evaluate(model, loader, crit, dev):
    """fp32 on purpose: an fp16 overflow must not be able to corrupt the metrics."""
    model.eval()
    om, sm, bm = Ordinal(NUM_LEVELS), Segmentation(NUM_CLASSES, IGNORE), Segmentation(2, IGNORE)
    tot, n = 0.0, 0
    for b in loader:
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        out = model(b["image"])
        for k, v in out.items():
            if v is not None and not torch.isfinite(v).all():
                raise Diverged(f"non-finite '{k}' output during validation")
        l = crit(out, b)
        tot += float(l["total"]); n += 1
        om.add(level_from_output(out, SEMANTIC_TO_LEVEL, NUM_LEVELS),
               b["ordinal"], b["building_mask"])
        sm.add(composed_semantic(out, SEMANTIC_TO_LEVEL, NUM_LEVELS), b["semantic"])
        bm.add(building_from_output(out).long(), b["building_mask"].long())
    f1 = om.f1()
    return {"val_loss": tot / max(n, 1), "QWK": om.qwk(), "MAE": om.mae(),
            "mIoU": sm.miou(), "mIoU_nobg": sm.miou(exclude={0}),
            "bIoU": bm.per_class_iou()[1],
            **{f"F1_{i}": f1[i] for i in range(NUM_LEVELS)}}


def main(a):
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not a.no_amp) and dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    cfg = {k: getattr(a, k) for k in CONFIG_KEYS}
    rev, chash = git_rev(), code_hash()
    stop_flag = os.path.join(a.out, "DIVERGED")
    if os.path.exists(stop_flag):
        print(f"[FATAL] {stop_flag} exists: this run diverged earlier "
              f"({open(stop_flag).read().strip()}). Not resuming.", file=sys.stderr)
        sys.exit(3)

    tri, trl = find_split(a.data, "train")
    vai, val = find_split(a.data, "val")
    tr = RescueNet(tri, trl, "train", crop=a.crop, eval_size=a.eval_size,
                   preproc=a.preproc, limit=a.limit)
    va = RescueNet(vai, val, "eval", eval_size=a.eval_size, limit=a.limit)
    print(f"train {len(tr)} | val {len(va)} {va.eval_hw} | git {rev} | code {chash} | {cfg}", flush=True)

    trL = DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers,
                     drop_last=True, pin_memory=True, persistent_workers=a.workers > 0)
    vaL = DataLoader(va, max(1, a.batch // 2), num_workers=a.workers, pin_memory=True)
    if len(trL) == 0:
        sys.exit(f"train set ({len(tr)}) smaller than one batch ({a.batch})")

    model = TriageNet(a.arch, NUM_CLASSES, NUM_LEVELS, sem=a.sem, sev=a.sev).to(dev)
    print(f"params {n_params(model):.2f}M", flush=True)
    enc = list(model.net.encoder.parameters())
    enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    if torch.cuda.device_count() > 1 and not a.single_gpu:
        model = torch.nn.DataParallel(model)
    bare = lambda m: m.module if isinstance(m, torch.nn.DataParallel) else m

    crit = Objective(NUM_LEVELS, a.lam, focal=bool(a.focal)).to(dev)
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr},
                             {"params": rest, "lr": a.lr * a.head_lr_mult}],
                            weight_decay=1e-2)
    total = a.epochs * len(trL)
    warm = min(a.warmup, max(1, total // 10))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (
        (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    hist, best, start = [], -1.0, 0
    ck_path = os.path.join(a.out, "last.pt")
    if a.resume and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        if ck.get("config") != cfg:
            sys.exit(f"refusing to resume {ck_path}: its config {ck.get('config')} "
                     f"!= current {cfg}. Move the old run directory away.")
        if ck.get("code_hash") != chash:
            sys.exit(f"refusing to resume {ck_path}: trained with code "
                     f"{ck.get('code_hash')} (git {ck.get('code')}), current code "
                     f"is {chash} (git {rev}).")
        bare(model).load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sch.load_state_dict(ck["sch"]); scaler.load_state_dict(ck["scaler"])
        hist, best, start = ck["hist"], ck["best"], ck["epoch"] + 1
        print(f"resumed @ epoch {start} (best QWK {best:.4f})", flush=True)

    bufs = bn_buffers(bare(model))
    for ep in range(start, a.epochs):
        t0 = time.time(); model.train()
        om, sm = Ordinal(NUM_LEVELS), Segmentation(NUM_CLASSES, IGNORE)
        run, steps, bad, bad_total = 0.0, 0, 0, 0
        for i, b in enumerate(trL):
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            saved = [t.clone() for t in bufs]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                out = model(b["image"]); l = crit(out, b)
            if not torch.isfinite(l["total"]):
                for t, s in zip(bufs, saved):         # undo BN-stat pollution
                    t.copy_(s)
                bad += 1; bad_total += 1
                print(f"  [warn] non-finite loss ep{ep} step{i} "
                      f"(sem {float(l['sem']):.3g} ord {float(l['ord']):.3g}); "
                      f"{bad} in a row", flush=True)
                if bad >= a.max_bad:
                    raise Diverged(f"{bad} consecutive non-finite losses at ep{ep} "
                                   f"step{i}: the model has diverged")
                continue
            bad = 0
            scaler.scale(l["total"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sch.step()
            run += float(l["total"]); steps += 1
            with torch.no_grad():
                om.add(level_from_output(out, SEMANTIC_TO_LEVEL, NUM_LEVELS),
                       b["ordinal"], b["building_mask"])
                sm.add(composed_semantic(out, SEMANTIC_TO_LEVEL, NUM_LEVELS), b["semantic"])
            if i % 20 == 0:
                print(f"ep {ep:03d} step {i:04d} loss {float(l['total']):.4f} "
                      f"lr {sch.get_last_lr()[0]:.2e}", flush=True)
        assert_finite(bare(model), f"after epoch {ep}")
        if bad_total > 0.05 * len(trL):
            raise Diverged(f"{bad_total}/{len(trL)} non-finite steps in epoch {ep}")

        row = {"epoch": ep, "train_loss": run / max(steps, 1), "skipped": bad_total,
               "train_QWK": om.qwk(), "train_MAE": om.mae(), "train_mIoU": sm.miou()}
        if (ep + 1) % a.val_every == 0 or ep == a.epochs - 1:
            row.update(evaluate(model, vaL, crit, dev))
        hist.append(row)
        json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=2)
        try:
            curves(hist, a.out)
        except Exception:                             # a plot must not kill a run
            print("  [warn] curves plot failed:", flush=True)
            traceback.print_exc()

        q = row.get("QWK")
        print(f"[ep {ep:03d}] loss {row['train_loss']:.3f} "
              f"QWK {row['train_QWK']:.3f}/{q if q is None else round(q,3)} "
              f"mIoU_nobg {row.get('mIoU_nobg', float('nan')):.3f} "
              f"skipped {bad_total} {time.time()-t0:.0f}s", flush=True)

        improved = q is not None and q > best
        if improved:
            best = q
        snap = {"model": bare(model).state_dict(), "opt": opt.state_dict(),
                "sch": sch.state_dict(), "scaler": scaler.state_dict(),
                "epoch": ep, "hist": hist, "best": best, "config": cfg, "code": rev,
                "code_hash": chash,
                "arch": a.arch, "head": a.head, "sem": a.sem, "sev": a.sev,
                "seed": a.seed, "preproc": a.preproc,
                "focal": a.focal, "eval_size": a.eval_size, "metrics": row}
        torch.save(snap, ck_path + ".tmp"); os.replace(ck_path + ".tmp", ck_path)
        if improved:
            torch.save(snap, os.path.join(a.out, "best.pt"))
            print(f"  best QWK {best:.4f}", flush=True)

    print(f"done | best QWK {best:.4f} | {a.out}", flush=True)


if __name__ == "__main__":
    a = args()
    try:
        main(a)
    except Diverged as e:
        print(f"\n[FATAL] {e}\nAborting so the job does not burn its allocation.",
              file=sys.stderr, flush=True)
        with open(os.path.join(a.out, "DIVERGED"), "w") as fh:   # blocks resubmits
            fh.write(f"{time.ctime()}: {e}\n")
        sys.exit(3)
