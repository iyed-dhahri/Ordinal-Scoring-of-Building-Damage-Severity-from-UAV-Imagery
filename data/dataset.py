"""
data/dataset.py
===============
RescueNet -> buildings + roads only.

RAW ids (verified against the masks with per-id visual probing, tools/probe_ids.py):
    0, 1, 11 -> background / ground / vegetation    2 -> water
    3..6     -> building intact, minor, major, destroyed   (3 = least damaged)
    7        -> vehicle    8 -> road    9 -> vegetation    10 -> pool
Id 0 is NOT rare: ~5% of train pixels (grass / bare ground), concentrated in the
higher-numbered frames, which is why a sorted first-N sample misses it.
Any id outside this table raises -- it must never be silently absorbed.

SCALE. Evaluation resizes the whole frame so its long side is `eval_size`
(~0.26x native for 4000x3000 frames). Training samples at that SAME ground
resolution: a training window of `crop` output pixels covers crop/s native
pixels, s = eval_size / long_side (times a scale jitter). Training at native
resolution and testing at 0.26x was a 4x train/test scale gap.

REMAPPED scheme used here (6 classes). Everything that is not a building or a
road becomes background, so the model focuses on the two classes that matter for
triage:
    0 background   1 bldg-intact   2 bldg-minor   3 bldg-major
    4 bldg-destroyed   5 road

Per sample the loader returns:
    image          (3,H,W) float32, ImageNet-normalised
    semantic       (H,W)   int64, 0..5
    ordinal        (H,W)   int64, damage level 0..3 (IGNORE where not a building)
    building_mask  (H,W)   uint8, 1 on building pixels (ordinal supervision mask)
"""
from __future__ import annotations
import os
from glob import glob

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# ---- class scheme ---------------------------------------------------------
RAW_TO_SEMANTIC = {          # raw mask id -> remapped semantic class
    0: 0, 1: 0, 11: 0, 2: 0, 7: 0, 9: 0, 10: 0,    # everything else -> background
    3: 1, 4: 2, 5: 3, 6: 4,                        # building damage levels
    8: 5,                                          # road
}
SEMANTIC_TO_LEVEL = {1: 0, 2: 1, 3: 2, 4: 3}       # semantic class -> damage level
SEM6_TO_SEM3 = [0, 1, 1, 1, 1, 2]                  # factorised: bg, building, road
CLASS3_NAMES = ["background", "building", "road"]
CLASS_NAMES = ["background", "bldg-intact", "bldg-minor",
               "bldg-major", "bldg-destroyed", "road"]
NUM_CLASSES = 6
NUM_LEVELS = 4
IGNORE = 255
BUILDING_CLASSES = [1, 2, 3, 4]
# crop sampling priority: rare severe damage first, then any building, then road
PRIORITY = [[5, 6], [3, 4], [8]]                   # in RAW ids

IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
MASK_EXTS = (".png", ".tif", ".tiff", ".jpg")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def find_split(root: str, split: str, img_dir="images", lbl_dir="labels"):
    """Accept <root>/<split>/images or <root>/DATA/<split>/images."""
    for base in (os.path.join(root, "DATA", split), os.path.join(root, split)):
        d = os.path.join(base, img_dir)
        if os.path.isdir(d):
            return d, os.path.join(base, lbl_dir)
    raise FileNotFoundError(f"no '{split}' split under {root}")


def _round32(v):
    return max(32, int(round(v / 32)) * 32)


_LUT = np.full(256, -1, np.int64)
for _rid, _cls in RAW_TO_SEMANTIC.items():
    _LUT[_rid] = _cls


def remap(raw: np.ndarray):
    """raw ids -> (semantic 0..5, ordinal 0..3 / IGNORE, building_mask)."""
    if raw.min() < 0 or raw.max() > 255:
        raise ValueError(f"raw mask ids out of range [{raw.min()}, {raw.max()}]")
    sem = _LUT[raw]
    if (sem < 0).any():
        bad = sorted(set(np.unique(raw[sem < 0]).tolist()))
        raise ValueError(f"raw mask ids {bad} are not in RAW_TO_SEMANTIC")
    ordi = np.full_like(sem, IGNORE)
    bmask = np.zeros_like(sem, dtype=np.uint8)
    for cls, lvl in SEMANTIC_TO_LEVEL.items():
        sel = sem == cls
        ordi[sel] = lvl
        bmask[sel] = 1
    return sem, ordi, bmask


class RescueNet(Dataset):
    """
    mode='eval'                      -> whole frame resized to eval_hw
    mode='train', preproc='simple'   -> whole frame resized to eval_hw + h-flip
    mode='train', preproc='frame'    -> whole frame at eval_hw + random zoom-in
                                        (x1-1.25), h/v flips, 180-degree rotation,
                                        photometric jitter (shape-preserving)
    mode='train', preproc='ours'     -> biased square crop at the eval ground
                                        resolution + scale jitter + D4 + photometric
    All training modes see objects at the scale they are evaluated at.
    """

    def __init__(self, img_dir, lbl_dir, mode="train", crop=512, eval_size=1024,
                 scale=(0.75, 1.5), bias=0.7, simple_preproc=False, limit=None,
                 preproc=None):
        assert mode in ("train", "eval")
        self.mode, self.crop, self.scale = mode, crop, scale
        self.preproc = preproc or ("simple" if simple_preproc else "ours")
        assert self.preproc in ("ours", "simple", "frame")
        self.bias, self.simple = bias, self.preproc == "simple"
        self.eval_size = eval_size
        self.files = []
        for e in IMG_EXTS:
            self.files += glob(os.path.join(img_dir, f"*{e}"))
        self.files = sorted(self.files)[:limit] if limit else sorted(self.files)
        if not self.files:
            raise FileNotFoundError(f"no images in {img_dir}")
        self.lbl_dir = lbl_dir
        with Image.open(self.files[0]) as im:
            w, h = im.size
        s = eval_size / max(h, w)
        self.eval_hw = (_round32(h * s), _round32(w * s))

    def __len__(self):
        return len(self.files)

    def _mask_of(self, img_path):
        """<stem>.<ext> or <stem>_lab.<ext>; anything else must be unambiguous."""
        stem = os.path.splitext(os.path.basename(img_path))[0]
        for suffix in ("", "_lab"):
            for e in MASK_EXTS:
                p = os.path.join(self.lbl_dir, stem + suffix + e)
                if os.path.exists(p):
                    return p
        hits = sorted(glob(os.path.join(self.lbl_dir, stem + "_*")))
        if len(hits) != 1:
            raise FileNotFoundError(f"{len(hits)} candidate masks for {img_path}: {hits[:3]}")
        return hits[0]

    def _crop_center(self, raw, rng, stride=8):
        """Bias the crop centre toward rare damage, then any building, then road."""
        H, W = raw.shape
        if rng.random() >= self.bias:
            return int(rng.integers(0, H)), int(rng.integers(0, W))
        sub = raw[::stride, ::stride]
        for group in PRIORITY:
            hit = np.isin(sub, group)
            if hit.any():
                ys, xs = np.nonzero(hit)
                i = int(rng.integers(0, len(ys)))
                return int(ys[i] * stride), int(xs[i] * stride)
        return int(rng.integers(0, H)), int(rng.integers(0, W))

    @staticmethod
    def _photometric(img, rng):
        """Brightness and contrast jitter, each with probability 0.8."""
        if rng.random() < 0.8:
            img = np.clip(img * (1 + rng.uniform(-0.25, 0.25)), 0, 1)
        if rng.random() < 0.8:
            m = img.mean()
            img = np.clip((img - m) * (1 + rng.uniform(-0.25, 0.25)) + m, 0, 1)
        return img

    @staticmethod
    def _decode(pil_img, out_scale):
        """JPEG decode at the coarsest DCT reduction that still has >= out_scale
        resolution (exact up to the final antialiased resize, and ~4x faster)."""
        W, H = pil_img.size
        pil_img.draft("RGB", (int(W * out_scale) + 1, int(H * out_scale) + 1))
        img = pil_img.convert("RGB")
        return img, img.size[0] / W

    def __getitem__(self, i):
        rng = np.random.default_rng(
            int(torch.randint(0, 2**31 - 1, (1,)).item()) if self.mode == "train" else i)
        img_p = self.files[i]
        pil_img = Image.open(img_p)
        pil_msk = Image.open(self._mask_of(img_p))
        if pil_img.size != pil_msk.size:
            raise ValueError(f"image/mask size mismatch {pil_img.size} vs "
                             f"{pil_msk.size} for {img_p}")
        W, H = pil_img.size
        s = self.eval_size / max(H, W)                       # eval ground resolution

        if self.mode == "eval" or self.preproc in ("simple", "frame"):
            # whole frame at the eval resolution (simple ablation: + h-flip only)
            h, w = self.eval_hw
            box = (0, 0, W, H)
            if self.mode == "train" and self.preproc == "frame":
                z = rng.uniform(1.0, 1.25)                   # zoom-in, keeps 4:3
                bw, bh = W / z, H / z
                x0, y0 = rng.uniform(0, W - bw), rng.uniform(0, H - bh)
                box = (x0, y0, x0 + bw, y0 + bh)
            im_d, r = self._decode(pil_img, w / (box[2] - box[0]))
            img = np.asarray(im_d.resize((w, h), Image.BILINEAR,
                                         box=tuple(v * r for v in box)), np.float32) / 255
            raw = np.asarray(pil_msk.resize((w, h), Image.NEAREST,
                                            box=tuple(round(v) for v in box))).astype(np.int64)
            if self.mode == "train" and rng.random() < 0.5:
                img, raw = img[:, ::-1].copy(), raw[:, ::-1].copy()
            if self.mode == "train" and self.preproc == "frame":
                if rng.random() < 0.5:                       # vertical flip
                    img, raw = img[::-1].copy(), raw[::-1].copy()
                if rng.random() < 0.5:                       # 180-degree rotation
                    img, raw = img[::-1, ::-1].copy(), raw[::-1, ::-1].copy()
                img = self._photometric(img, rng)

        else:
            # ours: biased square window covering crop/s native px (x jitter),
            # kept inside the frame, resampled to crop x crop
            raw_full = np.asarray(pil_msk)
            cy, cx = self._crop_center(raw_full, rng)
            win = self.crop / s * rng.uniform(*self.scale)
            win = int(round(min(win, H, W)))
            y0 = int(np.clip(cy - win // 2, 0, H - win))
            x0 = int(np.clip(cx - win // 2, 0, W - win))
            box = (x0, y0, x0 + win, y0 + win)
            im_d, r = self._decode(pil_img, self.crop / win)
            img = np.asarray(im_d.resize((self.crop, self.crop), Image.BILINEAR,
                                         box=tuple(v * r for v in box)), np.float32) / 255
            raw = np.asarray(pil_msk.resize((self.crop, self.crop), Image.NEAREST,
                                            box=box)).astype(np.int64)
            k = int(rng.integers(0, 4))                      # D4: aerial has no "up"
            if k:
                img, raw = np.rot90(img, k), np.rot90(raw, k)
            if rng.random() < 0.5:
                img, raw = img[:, ::-1], raw[:, ::-1]
            img, raw = np.ascontiguousarray(img), np.ascontiguousarray(raw)
            img = self._photometric(img, rng)

        sem, ordi, bmask = remap(raw)
        img = ((img - MEAN) / STD).transpose(2, 0, 1)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(img, np.float32)),
            "semantic": torch.from_numpy(sem),
            "ordinal": torch.from_numpy(ordi),
            "building_mask": torch.from_numpy(bmask),
        }


def denormalize(chw_or_hwc: np.ndarray) -> np.ndarray:
    """For visualisation: normalised array -> RGB in [0,1]."""
    a = chw_or_hwc
    if a.ndim == 3 and a.shape[0] == 3:
        a = a.transpose(1, 2, 0)
    return np.clip(a * STD + MEAN, 0, 1)
