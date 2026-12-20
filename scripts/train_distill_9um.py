#!/usr/bin/env python3
"""
Phase 2: Native 9 um 3D Ink Distillation (reader-v3 -> stos-25.57m-linear-fs4)
All 15 train/val/test regions verified 100% 'clear' by ink3d-check --strict.
Strict held-out test sets (NEVER used in training or checkpoint selection):
  - PHerc0211_cropA (exact Phase 1 crop, unseen GP scroll, 9.362 um 113 keV, vs reader-v3)
  - PHerc0211_cropB (2nd disjoint crop on unseen GP scroll PHerc0211, vs reader-v3)
  - PHerc0139_w039  (exact Phase 1 crop, unseen 9 um scroll, vs HUMAN inklabels.zarr)
Validation set (checkpoint selection only):
  - PHerc1447_w062  (2 crops on unseen winding of PHerc1447)
Training set (10 crops across 3 scrolls, 5 segments, both 8.64 um 116 keV & 9.366 um 113 keV):
  - PHerc1447 w058 (3 crops), w060 (2 crops)
  - PHerc0800 s0 (1 crop), s1 (1 crop)
  - PHerc0841 w00 (3 crops)
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

import fsspec
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
import tifffile
import torch
from torch.nn import functional as F
import zarr

Image.MAX_IMAGE_PIXELS = None

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
WORK = Path(os.environ.get("WORK_DIR", "./work_p2"))
WORK.mkdir(parents=True, exist_ok=True)
(WORK / "data").mkdir(exist_ok=True)
(WORK / "preds").mkdir(exist_ok=True)
(WORK / "figures").mkdir(exist_ok=True)
(WORK / "checkpoints").mkdir(exist_ok=True)

MODEL_PY = WORK / "stos_model.py"
if not MODEL_PY.exists():
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/ScrollPrize/villa/main/vesuvius/src/vesuvius/ink_detection/stos/model.py",
        MODEL_PY,
    )
sys.path.insert(0, str(WORK))
import stos_model  # type: ignore

CKPT_PATH = WORK / "stos-25.57m-linear-fs4.pt"
if not CKPT_PATH.exists():
    print("Downloading stos checkpoint (98 MiB)...", flush=True)
    urllib.request.urlretrieve(
        "https://huggingface.co/scrollprize/stos/resolve/main/stos-25.57m-linear-fs4.pt",
        CKPT_PATH,
    )

# Dataset specification — 100% verified 'clear' by ink3d-check --strict
SEG_SOURCES = {
    "PHerc1447_w058": {
        "scroll": "PHerc1447", "px_um": 8.640,
        "volume": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc1447/segments/20260928183143-w058/mesh/20260928183143-on-20250521151220-8.64um.tifxyz",
        "ref_type": "reader_v3",
        "ref_path": "PHerc1447/segments/20260928183143-w058/ink-detection/PHerc1447-20260928183143-8.64um-1.2m-116keV-volume-20250521151220-20261019111505-reader-v3-tile384-stride192.tif",
    },
    "PHerc1447_w060": {
        "scroll": "PHerc1447", "px_um": 8.640,
        "volume": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc1447/segments/20260928183144-w060/mesh/20260928183144-on-20250521151220-8.64um.tifxyz",
        "ref_type": "reader_v3",
        "ref_path": "PHerc1447/segments/20260928183144-w060/ink-detection/PHerc1447-20260928183144-8.64um-1.2m-116keV-volume-20250521151220-20261019111505-reader-v3-tile384-stride192.tif",
    },
    "PHerc1447_w062": {
        "scroll": "PHerc1447", "px_um": 8.640,
        "volume": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc1447/segments/20260928183145-w062/mesh/20260928183145-on-20250521151220-8.64um.tifxyz",
        "ref_type": "reader_v3",
        "ref_path": "PHerc1447/segments/20260928183145-w062/ink-detection/PHerc1447-20260928183145-8.64um-1.2m-116keV-volume-20250521151220-20261019111505-reader-v3-tile384-stride192.tif",
    },
    "PHerc0800_s0": {
        "scroll": "PHerc0800", "px_um": 8.640,
        "volume": "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc0800/segments/20251028213516-auto_grown_20251028213516907/mesh/20251028213516-on-20250521135224-8.64um.tifxyz",
        "ref_type": "reader_v3",
        "ref_path": "PHerc0800/segments/20251028213516-auto_grown_20251028213516907/ink-detection/PHerc0800-20251028213516-8.64um-1.2m-116keV-volume-20250521135224-20261019111505-reader-v3-tile384-stride192.tif",
    },
    "PHerc0800_s1": {
        "scroll": "PHerc0800", "px_um": 8.640,
        "volume": "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc0800/segments/20251028220042-auto_grown_20251028220042762/mesh/20251028220042-on-20250521135224-8.64um.tifxyz",
        "ref_type": "reader_v3",
        "ref_path": "PHerc0800/segments/20251028220042-auto_grown_20251028220042762/ink-detection/PHerc0800-20251028220042-8.64um-1.2m-116keV-volume-20250521135224-20261019111505-reader-v3-tile384-stride192.tif",
    },
    "PHerc0841_w00": {
        "scroll": "PHerc0841", "px_um": 9.366,
        "volume": "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz",
        "ref_type": "reader_v3",
        "ref_path": "PHerc0841/segments/20260220213127-w00/ink-detection/PHerc0841-20260220213127-9.366um-1.2m-113keV-volume-20250821151531-20261019111505-reader-v3-tile384-stride192.tif",
    },
    "PHerc0211_test": {
        "scroll": "PHerc0211", "px_um": 9.362,
        "volume": "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz",
        "ref_type": "reader_v3",
        "ref_path": "PHerc0211/segments/20261028201525-crop1711-lines123-v9/ink-detection/PHerc0211-20261028201525-9.362um-1.2m-113keV-volume-20250821151803-20261019111505-reader-v3-tile384-stride192.tif",
    },
    "PHerc0139_w039": {
        "scroll": "PHerc0139", "px_um": 9.362,
        "volume": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0139/segments/20260302000000-w039_2026030210/mesh/20260302000000-on-20250728140407-9.362um.tifxyz",
        "ref_type": "human_labels",
        "ref_path": None,
    },
}

CROPS = [
    # TRAIN (10 crops across 3 scrolls)
    {"id": "tr_1447_w058_0", "seg": "PHerc1447_w058", "split": "train", "r0": 3072, "c0": 2048, "size": 512},
    {"id": "tr_1447_w058_1", "seg": "PHerc1447_w058", "split": "train", "r0": 3584, "c0": 1536, "size": 512},
    {"id": "tr_1447_w058_2", "seg": "PHerc1447_w058", "split": "train", "r0": 1024, "c0": 2560, "size": 512},
    {"id": "tr_1447_w060_0", "seg": "PHerc1447_w060", "split": "train", "r0": 3072, "c0": 1536, "size": 512},
    {"id": "tr_1447_w060_1", "seg": "PHerc1447_w060", "split": "train", "r0": 1536, "c0": 3072, "size": 512},
    {"id": "tr_0800_s0_0",   "seg": "PHerc0800_s0",   "split": "train", "r0": 1024, "c0": 512,  "size": 512},
    {"id": "tr_0800_s1_0",   "seg": "PHerc0800_s1",   "split": "train", "r0": 1024, "c0": 512,  "size": 512},
    {"id": "tr_0841_w00_0",  "seg": "PHerc0841_w00",  "split": "train", "r0": 2048, "c0": 2560, "size": 512},
    {"id": "tr_0841_w00_1",  "seg": "PHerc0841_w00",  "split": "train", "r0": 512,  "c0": 3072, "size": 512},
    {"id": "tr_0841_w00_2",  "seg": "PHerc0841_w00",  "split": "train", "r0": 3072, "c0": 3072, "size": 512},
    # VAL (2 crops on unseen winding PHerc1447 w062)
    {"id": "val_1447_w062_0", "seg": "PHerc1447_w062", "split": "val", "r0": 1536, "c0": 2048, "size": 512},
    {"id": "val_1447_w062_1", "seg": "PHerc1447_w062", "split": "val", "r0": 2048, "c0": 3584, "size": 512},
    # STRICT HELD-OUT TEST (NEVER touched in training or checkpoint selection)
    {"id": "test_0211_cropA", "seg": "PHerc0211_test", "split": "test", "r0": 400,  "c0": 3900, "size": 512},
    {"id": "test_0211_cropB", "seg": "PHerc0211_test", "split": "test", "r0": 1024, "c0": 4096, "size": 512},
    {"id": "test_0139_w039",  "seg": "PHerc0139_w039", "split": "test", "r0": 4300, "c0": 2400, "size": 512},
]


def open_s3_zarr_level0(rel_path: str):
    url = f"{S3}/{rel_path.rstrip('/')}/0"
    store = fsspec.get_mapper(url)
    return zarr.open(store, mode="r")


def load_tifxyz_crop(tifxyz_dir: Path, r0: int, c0: int, size: int = 512):
    meta = json.load(open(tifxyz_dir / "meta.json"))
    scale = meta.get("scale", [0.05, 0.05])
    sy, sx = float(scale[0]), float(scale[1])
    x_g = tifffile.imread(tifxyz_dir / "x.tif").astype(np.float64)
    y_g = tifffile.imread(tifxyz_dir / "y.tif").astype(np.float64)
    z_g = tifffile.imread(tifxyz_dir / "z.tif").astype(np.float64)
    valid_g = ((x_g > 0) & (y_g > 0) & (z_g > 0) & np.isfinite(x_g) & np.isfinite(y_g) & np.isfinite(z_g)).astype(np.float64)

    rr = (np.arange(r0, r0 + size, dtype=np.float64) + 0.5) * sy - 0.5
    cc = (np.arange(c0, c0 + size, dtype=np.float64) + 0.5) * sx - 0.5
    RR, CC = np.meshgrid(rr, cc, indexing="ij")
    coords = np.stack([RR, CC], axis=0)

    x_hw = map_coordinates(x_g, coords, order=1, mode="nearest")
    y_hw = map_coordinates(y_g, coords, order=1, mode="nearest")
    z_hw = map_coordinates(z_g, coords, order=1, mode="nearest")
    v_hw = map_coordinates(valid_g, coords, order=1, mode="constant", cval=0.0) > 0.999
    pts_zyx = np.stack([z_hw, y_hw, x_hw], axis=-1).astype(np.float32)

    dr = np.gradient(pts_zyx, axis=0)
    dc = np.gradient(pts_zyx, axis=1)
    n = np.cross(dr, dc)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n_unit = np.where(norm > 1e-6, n / np.maximum(norm, 1e-6), 0.0).astype(np.float32)
    return pts_zyx, v_hw, n_unit


def prepare_all_crops() -> dict[str, dict]:
    print("=== Preparing 15 crops (10 train, 2 val, 3 held-out test) ===", flush=True)
    seg_cache = {}
    zarr_cache = {}
    loaded = {}

    for c in CROPS:
        cid = c["id"]
        seg_name = c["seg"]
        src = SEG_SOURCES[seg_name]
        r0, c0, sz = c["r0"], c["c0"], c["size"]

        # Download tifxyz + reader_v3 once per segment
        sdir = WORK / "data" / seg_name
        tdir = sdir / "tifxyz"
        tdir.mkdir(parents=True, exist_ok=True)
        for fn in ["meta.json", "x.tif", "y.tif", "z.tif"]:
            p = tdir / fn
            if not p.exists():
                urllib.request.urlretrieve(f"{S3}/{src['tifxyz']}/{fn}", p)

        if src["ref_type"] == "reader_v3":
            rp = sdir / "reader_v3.tif"
            if not rp.exists():
                print(f"  Downloading {seg_name} reader_v3.tif...", flush=True)
                urllib.request.urlretrieve(f"{S3}/{src['ref_path']}", rp)
            if seg_name not in seg_cache:
                seg_cache[seg_name] = np.array(Image.open(rp))
            rv = seg_cache[seg_name][r0 : r0 + sz, c0 : c0 + sz]
            ref_cont = rv.astype(np.float32) / 255.0
            ref_bin = rv > 160
            eval_mask_extra = np.ones((sz, sz), dtype=bool)
        else:
            ink_crop = np.load(WORK / "data" / "PHerc0139" / "ink_crop.npy")[:sz, :sz]
            sup_crop = np.load(WORK / "data" / "PHerc0139" / "sup_crop.npy")[:sz, :sz]
            ref_bin = ink_crop > 0
            ref_cont = ref_bin.astype(np.float32)
            eval_mask_extra = sup_crop > 0

        pts_zyx, valid_hw, normals_zyx = load_tifxyz_crop(tdir, r0, c0, sz)
        eval_mask = valid_hw & eval_mask_extra

        vp = pts_zyx[valid_hw]
        margin = 72
        bz0 = max(0, int(np.floor(vp[:, 0].min())) - margin)
        by0 = max(0, int(np.floor(vp[:, 1].min())) - margin)
        bx0 = max(0, int(np.floor(vp[:, 2].min())) - margin)
        bz1 = int(np.ceil(vp[:, 0].max())) + margin
        by1 = int(np.ceil(vp[:, 1].max())) + margin
        bx1 = int(np.ceil(vp[:, 2].max())) + margin

        sub_cache = WORK / "data" / f"ct_{cid}.npy"
        if sub_cache.exists():
            ct_sub = np.load(sub_cache)
            # Recompute exact bz1..bx1 from cached shape
            bz1, by1, bx1 = bz0 + ct_sub.shape[0], by0 + ct_sub.shape[1], bx0 + ct_sub.shape[2]
        else:
            if src["volume"] not in zarr_cache:
                zarr_cache[src["volume"]] = open_s3_zarr_level0(src["volume"])
            arr = zarr_cache[src["volume"]]
            bz1, by1, bx1 = min(bz1, arr.shape[0]), min(by1, arr.shape[1]), min(bx1, arr.shape[2])
            t0 = time.time()
            raw = np.asarray(arr[bz0:bz1, by0:by1, bx0:bx1])
            if raw.dtype == np.uint8:
                ct_sub = (raw.astype(np.float32) / 255.0)
            elif raw.dtype == np.uint16:
                ct_sub = (raw.astype(np.float32) / 65535.0)
            else:
                ct_sub = raw.astype(np.float32)
            np.save(sub_cache, ct_sub)
            print(f"  Fetched {cid:16s} ({src['scroll']} {src['px_um']}um) shape={ct_sub.shape} z=[{int(vp[:,0].min())},{int(vp[:,0].max())}] ink>160={ref_bin[eval_mask].mean():.3f} ({time.time()-t0:.1f}s)", flush=True)

        pts_local = pts_zyx.copy()
        pts_local[..., 0] -= bz0
        pts_local[..., 1] -= by0
        pts_local[..., 2] -= bx0

        # Precompute flat arrays for fast training view sampling
        pts_flat = pts_local[valid_hw]          # (N, 3)
        nrm_flat = normals_zyx[valid_hw]        # (N, 3)
        tgt_flat = ref_cont[valid_hw]           # (N,)
        pos_idx = np.flatnonzero(tgt_flat > 0.35)
        all_idx = np.arange(len(tgt_flat), dtype=np.int64)

        loaded[cid] = {
            "id": cid,
            "split": c["split"],
            "scroll": src["scroll"],
            "px_um": src["px_um"],
            "ref_type": src["ref_type"],
            "ct": ct_sub,                       # float32 [0,1] on CPU
            "valid_ct": ct_sub > 0.005,         # bool on CPU
            "pts_local": pts_local,             # (H,W,3)
            "valid_hw": valid_hw,               # (H,W)
            "eval_mask": eval_mask,             # (H,W)
            "normals": normals_zyx,             # (H,W,3)
            "ref_cont": ref_cont,               # (H,W)
            "ref_bin": ref_bin,                 # (H,W)
            "pts_flat": pts_flat,
            "nrm_flat": nrm_flat,
            "tgt_flat": tgt_flat,
            "pos_idx": pos_idx,
            "all_idx": all_idx,
        }
        np.save(WORK / "preds" / f"{cid}_ref.npy", ref_cont)

    seg_cache.clear()
    print(f"Loaded all {len(loaded)} crops cleanly.", flush=True)
    return loaded


def normalize_windows(ct_BDHW: torch.Tensor, val_BDHW: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "raw":
        return torch.where(val_BDHW, ct_BDHW, 0.0)
    seen = val_BDHW.to(ct_BDHW.dtype)
    cnt = seen.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1.0)
    mean = (ct_BDHW * seen).sum(dim=(1, 2, 3), keepdim=True) / cnt
    var = (((ct_BDHW - mean) ** 2) * seen).sum(dim=(1, 2, 3), keepdim=True) / cnt
    z = (ct_BDHW - mean) / (var + 1e-5).sqrt()
    return torch.where(val_BDHW, z.clamp(-5.0, 5.0), 0.0)


def sample_train_view(crop: dict, rng: np.random.Generator, side: int = 128, max_pts: int = 4096):
    ct = crop["ct"]
    Dz, Dy, Dx = ct.shape
    pts_all = crop["pts_flat"]
    nrm_all = crop["nrm_flat"]
    tgt_all = crop["tgt_flat"]

    # 55% centered near ink, 45% uniform on surface
    if len(crop["pos_idx"]) > 0 and rng.random() < 0.55:
        center_i = int(rng.choice(crop["pos_idx"]))
    else:
        center_i = int(rng.integers(0, len(pts_all)))
    cp = pts_all[center_i] + rng.uniform(-24.0, 24.0, size=3)

    oz = int(np.floor(cp[0] - side / 2.0))
    oy = int(np.floor(cp[1] - side / 2.0))
    ox = int(np.floor(cp[2] - side / 2.0))

    # Extract 128^3 with zero padding if out of bounds
    win = np.zeros((side, side, side), dtype=np.float32)
    sz0, sy0, sx0 = max(0, oz), max(0, oy), max(0, ox)
    sz1, sy1, sx1 = min(Dz, oz + side), min(Dy, oy + side), min(Dx, ox + side)
    if sz1 > sz0 and sy1 > sy0 and sx1 > sx0:
        win[sz0 - oz : sz1 - oz, sy0 - oy : sy1 - oy, sx0 - ox : sx1 - ox] = ct[sz0:sz1, sy0:sy1, sx0:sx1]
    val = win > 0.005

    # Points inside [4, side-4)^3
    rel = pts_all - np.array([oz, oy, ox], dtype=np.float32)
    inside = (
        (rel[:, 0] >= 4.0) & (rel[:, 0] <= side - 5.0) &
        (rel[:, 1] >= 4.0) & (rel[:, 1] <= side - 5.0) &
        (rel[:, 2] >= 4.0) & (rel[:, 2] <= side - 5.0)
    )
    idx = np.flatnonzero(inside)
    if len(idx) == 0:
        return None
    if len(idx) > max_pts:
        idx = rng.choice(idx, size=max_pts, replace=False)

    pts = rel[idx].copy()
    nrm = nrm_all[idx].copy()
    tgt = tgt_all[idx].copy()

    # Exact 3D geometric augmentations: random axis flips + random Y-X transpose (16 symmetries)
    for ax in range(3):
        if rng.random() < 0.5:
            win = np.flip(win, axis=ax)
            val = np.flip(val, axis=ax)
            pts[:, ax] = (side - 1.0) - pts[:, ax]
            nrm[:, ax] = -nrm[:, ax]
    if rng.random() < 0.5:
        win = np.swapaxes(win, 1, 2)
        val = np.swapaxes(val, 1, 2)
        pts = pts[:, [0, 2, 1]]
        nrm = nrm[:, [0, 2, 1]]

    return np.ascontiguousarray(win), np.ascontiguousarray(val), pts, nrm, tgt


def augment_intensity(ct_BDHW: torch.Tensor, val_BDHW: torch.Tensor, norm_mode: str) -> torch.Tensor:
    B = ct_BDHW.shape[0]
    device = ct_BDHW.device
    scale = torch.empty((B, 1, 1, 1), device=device).uniform_(0.85, 1.15)
    if norm_mode == "zscore":
        shift = torch.empty((B, 1, 1, 1), device=device).uniform_(-0.15, 0.15)
        noise = torch.randn_like(ct_BDHW) * 0.04
        out = ct_BDHW * scale + shift + noise
    else:
        shift = torch.empty((B, 1, 1, 1), device=device).uniform_(-0.04, 0.04)
        noise = torch.randn_like(ct_BDHW) * 0.015
        out = (ct_BDHW * scale + shift + noise).clamp(0.0, 1.0)
    return torch.where(val_BDHW, out, 0.0)


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum()
    denom = probs.sum() + targets.sum()
    return 1.0 - (2.0 * inter + eps) / (denom + eps)


def distill_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    dice = soft_dice_loss(logits, targets)
    return 0.7 * bce + 0.3 * dice


def infer_crop(
    model,
    crop: dict,
    *,
    norm_mode: str,
    step: int = 64,
    batch_size: int = 12,
    tta_flips: bool = False,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact Phase 1 native 9 um sliding-window inference on surface (d=0 and normal +-1 max)."""
    side = model.config.view_side
    stride = model.config.field_stride
    reach = float(side - stride)

    ct_gpu = torch.from_numpy(crop["ct"]).to(device)
    val_gpu = torch.from_numpy(crop["valid_ct"]).to(device)
    Dz, Dy, Dx = ct_gpu.shape
    valid_hw = crop["valid_hw"]
    H, W = valid_hw.shape

    pts_p3 = crop["pts_local"][valid_hw]
    nrm_p3 = crop["normals"][valid_hw]
    P = len(pts_p3)

    cell_p3 = np.floor(pts_p3 / step).astype(np.int64)
    rem_p3 = pts_p3 - step * cell_p3
    max_back = int(reach) // step
    cell_min = cell_p3.min(axis=0)
    cell_max = cell_p3.max(axis=0)
    span = cell_max - cell_min + 1
    c_sy = int(span[2]) + 1
    c_sz = (int(span[1]) + 1) * c_sy

    def pack(c, orig, sy, sz):
        s = c - orig
        return (s[:, 0] * sz + s[:, 1] * sy + s[:, 2]).astype(np.int64)

    cell_keys = pack(cell_p3, cell_min, c_sy, c_sz)
    order = np.argsort(cell_keys, kind="stable")
    sorted_keys = cell_keys[order]
    pts_sorted = pts_p3[order]
    nrm_sorted = nrm_p3[order]

    win_min = cell_min - max_back
    w_sy = int(span[2]) + max_back + 1
    w_sz = (int(span[1]) + max_back + 1) * w_sy
    parts = []
    for dz in range(-max_back, 1):
        ok_z = rem_p3[:, 0] <= reach + dz * step
        if not ok_z.any(): continue
        for dy in range(-max_back, 1):
            ok_zy = ok_z & (rem_p3[:, 1] <= reach + dy * step)
            if not ok_zy.any(): continue
            for dx in range(-max_back, 1):
                ok = ok_zy & (rem_p3[:, 2] <= reach + dx * step)
                if not ok.any(): continue
                wk = cell_p3[ok] + np.array([dz, dy, dx], dtype=np.int64)
                parts.append(np.unique(pack(wk, win_min, w_sy, w_sz)))
    uniq_w = np.unique(np.concatenate(parts))
    wz = uniq_w // w_sz
    wrem = uniq_w - wz * w_sz
    wy = wrem // w_sy
    wx = wrem - wy * w_sy
    windows = np.stack([wz, wy, wx], axis=1) + win_min

    fwd_off = np.array(
        [[dz, dy, dx] for dz in range(max_back + 1) for dy in range(max_back + 1) for dx in range(max_back + 1)],
        dtype=np.int64,
    )
    F_cnt = len(fwd_off)

    d_offsets = (-1.0, 0.0, 1.0)
    totals = {d: np.zeros(P, dtype=np.float64) for d in d_offsets}
    weights = {d: np.zeros(P, dtype=np.float64) for d in d_offsets}

    sigma = side / 8.0
    half = (side - 1) / 2.0
    flip_configs = [()] if not tta_flips else [(), (1,), (2,), (3,)]

    model.eval()
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            bw = windows[i : i + batch_size]
            B = len(bw)
            origins = bw * step

            ct_BDHW = torch.zeros((B, side, side, side), dtype=torch.float32, device=device)
            val_BDHW = torch.zeros((B, side, side, side), dtype=torch.bool, device=device)
            for k in range(B):
                oz, oy, ox = int(origins[k, 0]), int(origins[k, 1]), int(origins[k, 2])
                sz0, sy0, sx0 = max(0, oz), max(0, oy), max(0, ox)
                sz1, sy1, sx1 = min(Dz, oz + side), min(Dy, oy + side), min(Dx, ox + side)
                if sz1 > sz0 and sy1 > sy0 and sx1 > sx0:
                    ct_BDHW[k, sz0 - oz : sz1 - oz, sy0 - oy : sy1 - oy, sx0 - ox : sx1 - ox] = ct_gpu[sz0:sz1, sy0:sy1, sx0:sx1]
                    val_BDHW[k, sz0 - oz : sz1 - oz, sy0 - oy : sy1 - oy, sx0 - ox : sx1 - ox] = val_gpu[sz0:sz1, sy0:sy1, sx0:sx1]
            if not val_BDHW.any():
                continue

            ct_norm = normalize_windows(ct_BDHW, val_BDHW, norm_mode)
            sp_V = torch.ones((B,), dtype=torch.float64, device=device)

            field_acc = None
            for fdims in flip_configs:
                c_in = torch.flip(ct_norm, dims=fdims) if fdims else ct_norm
                v_in = torch.flip(val_BDHW, dims=fdims) if fdims else val_BDHW
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    fld = model(c_in, v_in, sp_V)
                fld = fld.float()
                if fdims:
                    fld = torch.flip(fld, dims=tuple(d + 1 for d in fdims))
                field_acc = fld if field_acc is None else (field_acc + fld)
            field_BCDHW = field_acc / len(flip_configs)

            cand = bw[:, None, :] + fwd_off[None, :, :]
            in_b = ((cand >= cell_min) & (cand <= cell_max)).all(axis=2)
            flat_in = np.flatnonzero(in_b.ravel())
            left = np.zeros(B * F_cnt, dtype=np.int64)
            right = np.zeros(B * F_cnt, dtype=np.int64)
            if len(flat_in) > 0:
                qk = pack(cand.reshape(-1, 3)[flat_in], cell_min, c_sy, c_sz)
                left[flat_in] = np.searchsorted(sorted_keys, qk, side="left")
                right[flat_in] = np.searchsorted(sorted_keys, qk, side="right")
            left = left.reshape(B, F_cnt)
            right = right.reshape(B, F_cnt)

            for k in range(B):
                slices = [np.arange(a, b, dtype=np.int64) for a, b in zip(left[k], right[k]) if b > a]
                if not slices: continue
                pos_Q = np.concatenate(slices)
                orig_3 = origins[k].astype(np.float64)
                for d in d_offsets:
                    vox_np = (pts_sorted[pos_Q] + d * nrm_sorted[pos_Q]) - orig_3
                    inside = ((vox_np >= 0.0) & (vox_np <= reach)).all(axis=1)
                    if not inside.any(): continue
                    pos_I = pos_Q[inside]
                    v_np_I = vox_np[inside].astype(np.float32)
                    v_I = torch.from_numpy(v_np_I).to(device)
                    near = torch.floor(v_I + 0.5).long().clamp(0, side - 1)
                    seen = val_BDHW[k, near[:, 0], near[:, 1], near[:, 2]]
                    if not seen.any(): continue
                    seen_np = seen.cpu().numpy()
                    idx_S = order[pos_I[seen_np]]
                    feat_SC = stos_model.sample_field(field_BCDHW[k], v_I[seen], stride)
                    logit_S = stos_model.ink_logits(model.ink, feat_SC).cpu().numpy().astype(np.float64)
                    gauss_S = np.exp(-((v_np_I[seen_np].astype(np.float64) - half) ** 2) / (2.0 * sigma**2)).prod(axis=-1)
                    totals[d][idx_S] += gauss_S * logit_S
                    weights[d][idx_S] += gauss_S

    probs = {}
    for d in d_offsets:
        p_hw = np.full((H, W), np.nan, dtype=np.float32)
        seen_p = weights[d] > 0
        out_p = np.full(P, np.nan, dtype=np.float32)
        out_p[seen_p] = (1.0 / (1.0 + np.exp(-np.clip(totals[d][seen_p] / weights[d][seen_p], -40.0, 40.0)))).astype(np.float32)
        p_hw[valid_hw] = out_p
        probs[d] = p_hw

    prob_d0 = probs[0.0]
    prob_nmax = np.nanmax(np.stack([probs[-1.0], probs[0.0], probs[1.0]], axis=0), axis=0)
    return prob_d0, prob_nmax, len(windows)


def compute_metrics(pred: np.ndarray, crop: dict) -> dict:
    m = crop["eval_mask"] & np.isfinite(pred)
    y_true = crop["ref_bin"][m].astype(np.int32)
    y_score = pred[m].astype(np.float64)
    if len(y_true) == 0 or y_true.sum() == 0 or y_true.sum() == len(y_true):
        return {"n_eval": int(len(y_true)), "error": "degenerate"}
    auc = float(roc_auc_score(y_true, y_score))
    ap = float(average_precision_score(y_true, y_score))
    best_f1, best_iou, best_th = 0.0, 0.0, 0.5
    for th in np.quantile(y_score, np.linspace(0.50, 0.99, 50)):
        pb = y_score >= th
        tp = float((pb & (y_true == 1)).sum())
        fp = float((pb & (y_true == 0)).sum())
        fn = float(((~pb) & (y_true == 1)).sum())
        f1 = (2 * tp) / max(2 * tp + fp + fn, 1.0)
        iou = tp / max(tp + fp + fn, 1.0)
        if f1 > best_f1:
            best_f1, best_iou, best_th = f1, iou, float(th)
    res = {
        "n_eval": int(len(y_true)),
        "pos_rate": round(float(y_true.mean()), 4),
        "roc_auc": round(auc, 4),
        "ap": round(ap, 4),
        "best_dice": round(best_f1, 4),
        "best_iou": round(best_iou, 4),
        "best_th": round(best_th, 4),
        "pred_mean": round(float(y_score.mean()), 4),
        "pred_p95": round(float(np.percentile(y_score, 95)), 4),
    }
    if crop["ref_type"] == "reader_v3":
        yc = crop["ref_cont"][m].astype(np.float64)
        res["pearson_r"] = round(float(pearsonr(yc, y_score)[0]), 4)
        res["spearman_rho"] = round(float(spearmanr(yc, y_score)[0]), 4)
    return res


def train_variant(
    variant_name: str,
    crops: dict[str, dict],
    *,
    norm_mode: str,
    freeze_encoder: bool,
    steps: int,
    batch_size: int,
    lr_head: float,
    lr_enc: float,
    val_every: int,
    seed: int,
    device: torch.device,
) -> dict:
    print(f"\n================ TRAIN VARIANT: {variant_name} (norm={norm_mode}, freeze_enc={freeze_encoder}, steps={steps}) ================", flush=True)
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model, ckpt_meta = stos_model.load_checkpoint(CKPT_PATH, weights="teacher", device=device)
    side = model.config.view_side
    stride = model.config.field_stride
    reach = float(side - stride)

    if freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
        param_groups = [
            {"params": [p for p in model.decoder.parameters() if p.requires_grad] + list(model.ink.parameters()), "lr": lr_head},
        ]
    else:
        param_groups = [
            {"params": list(model.encoder.parameters()) + list(model.attention.parameters()), "lr": lr_enc},
            {"params": list(model.decoder.parameters()) + list(model.ink.parameters()), "lr": lr_head},
        ]

    opt = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    warmup = max(50, steps // 20)

    def lr_lambda(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / float(warmup)
        prog = float(step_i - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Scroll-balanced sampling across PHerc1447, PHerc0800, PHerc0841
    train_by_scroll: dict[str, list[dict]] = {}
    for c in crops.values():
        if c["split"] == "train":
            train_by_scroll.setdefault(c["scroll"], []).append(c)
    scroll_names = sorted(train_by_scroll.keys())
    val_crops = [c for c in crops.values() if c["split"] == "val"]

    history = []
    best_val_score = -1.0
    best_step = 0
    best_state = None
    running_loss = 0.0
    loss_cnt = 0

    for step in range(1, steps + 1):
        model.train()
        wins, vals, pts_list, nrm_list, tgt_list = [], [], [], [], []
        attempts = 0
        while len(wins) < batch_size and attempts < batch_size * 6:
            attempts += 1
            sc_name = scroll_names[int(rng.integers(0, len(scroll_names)))]
            crop = train_by_scroll[sc_name][int(rng.integers(0, len(train_by_scroll[sc_name])))]
            samp = sample_train_view(crop, rng, side=side, max_pts=4096)
            if samp is None:
                continue
            w, v, p, n, t = samp
            wins.append(w); vals.append(v); pts_list.append(p); nrm_list.append(n); tgt_list.append(t)

        ct_t = torch.from_numpy(np.stack(wins, axis=0)).to(device)
        val_t = torch.from_numpy(np.stack(vals, axis=0)).to(device)
        ct_in = normalize_windows(ct_t, val_t, norm_mode)
        ct_in = augment_intensity(ct_in, val_t, norm_mode)
        sp_V = torch.ones((len(wins),), dtype=torch.float64, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            field_BCDHW = model(ct_in, val_t, sp_V)

        field_f = field_BCDHW.float()
        losses = []
        for k in range(len(wins)):
            p0 = torch.from_numpy(pts_list[k]).to(device)
            nv = torch.from_numpy(nrm_list[k]).to(device)
            tg = torch.from_numpy(tgt_list[k]).to(device)

            pm1 = (p0 - nv).clamp(0.0, reach)
            pp1 = (p0 + nv).clamp(0.0, reach)
            p0c = p0.clamp(0.0, reach)

            f0 = stos_model.sample_field(field_f[k], p0c, stride)
            fm1 = stos_model.sample_field(field_f[k], pm1, stride)
            fp1 = stos_model.sample_field(field_f[k], pp1, stride)

            l0 = stos_model.ink_logits(model.ink, f0)
            lm1 = stos_model.ink_logits(model.ink, fm1)
            lp1 = stos_model.ink_logits(model.ink, fp1)
            lmax = torch.amax(torch.stack([lm1, l0, lp1], dim=0), dim=0)

            losses.append(0.6 * distill_loss(l0, tg) + 0.4 * distill_loss(lmax, tg))

        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        running_loss += float(loss.item())
        loss_cnt += 1

        if step % val_every == 0 or step == steps:
            avg_loss = running_loss / max(1, loss_cnt)
            running_loss, loss_cnt = 0.0, 0
            val_aucs, val_aps, val_dices = [], [], []
            for vc in val_crops:
                p_d0, p_nm, _ = infer_crop(model, vc, norm_mode=norm_mode, device=device)
                m0 = compute_metrics(p_d0, vc)
                val_aucs.append(m0["roc_auc"])
                val_aps.append(m0["ap"])
                val_dices.append(m0["best_dice"])
            mean_auc = float(np.mean(val_aucs))
            mean_ap = float(np.mean(val_aps))
            mean_dice = float(np.mean(val_dices))
            sel_score = 0.5 * mean_auc + 0.5 * mean_ap
            rec = {
                "step": step,
                "train_loss": round(avg_loss, 4),
                "val_auc": round(mean_auc, 4),
                "val_ap": round(mean_ap, 4),
                "val_dice": round(mean_dice, 4),
                "sel_score": round(sel_score, 4),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            mark = ""
            if sel_score > best_val_score:
                best_val_score = sel_score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = " *BEST*"
            print(f"  [{variant_name}] step={step:4d}/{steps} loss={avg_loss:.4f} val_auc={mean_auc:.4f} val_ap={mean_ap:.4f} val_dice={mean_dice:.4f} ({rec['elapsed_s']}s){mark}", flush=True)

    # Restore best VAL checkpoint and save in official stos checkpoint format
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device).eval()

    ckpt_out = WORK / "checkpoints" / f"best_stos_9um_{variant_name}.pt"
    raw_orig = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    save_obj = {
        "settings": raw_orig["settings"],
        "teacher": best_state,
        "phase2_meta": {
            "variant": variant_name,
            "norm_mode": norm_mode,
            "freeze_encoder": freeze_encoder,
            "steps": steps,
            "best_step": best_step,
            "best_val_score": round(best_val_score, 4),
        },
    }
    torch.save(save_obj, ckpt_out)

    # Evaluate best VAL checkpoint on VAL + STRICT HELD-OUT TEST crops
    eval_results = {}
    for cid, c in crops.items():
        if c["split"] not in ("val", "test"):
            continue
        t_inf = time.time()
        p_d0, p_nm, n_win = infer_crop(model, c, norm_mode=norm_mode, device=device)
        dt = time.time() - t_inf
        m_d0 = compute_metrics(p_d0, c)
        m_nm = compute_metrics(p_nm, c)
        eval_results[cid] = {"d0": m_d0, "nmax": m_nm, "n_windows": n_win, "time_s": round(dt, 2)}
        np.save(WORK / "preds" / f"{cid}_{variant_name}_d0.npy", p_d0)
        np.save(WORK / "preds" / f"{cid}_{variant_name}_nmax.npy", p_nm)
        print(f"  EVAL {variant_name:12s} | {cid:16s} ({c['split']:4s}) | d0 AUC={m_d0['roc_auc']:.4f} AP={m_d0['ap']:.4f} Dice={m_d0['best_dice']:.4f} r={m_d0.get('pearson_r','-')} | ±1nrm AUC={m_nm['roc_auc']:.4f} AP={m_nm['ap']:.4f} ({dt:.1f}s)", flush=True)

    return {
        "variant": variant_name,
        "norm_mode": norm_mode,
        "freeze_encoder": freeze_encoder,
        "steps": steps,
        "best_step": best_step,
        "best_val_score": round(best_val_score, 4),
        "train_time_s": round(time.time() - t0, 1),
        "history": history,
        "eval": eval_results,
    }


def make_figures(crops: dict[str, dict], results: dict, best_variant: str):
    # 1. Training curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150)
    for vname, vres in results["variants"].items():
        hist = vres["history"]
        xs = [h["step"] for h in hist]
        axes[0].plot(xs, [h["train_loss"] for h in hist], marker="o", label=vname)
        axes[1].plot(xs, [h["val_auc"] for h in hist], marker="o", label=vname)
        axes[2].plot(xs, [h["val_ap"] for h in hist], marker="o", label=vname)
    axes[0].set_title("Train Loss (BCE + Soft Dice)"); axes[0].set_xlabel("Step"); axes[0].grid(alpha=0.3); axes[0].legend()
    axes[1].set_title("Val ROC-AUC (PHerc1447 w062)"); axes[1].set_xlabel("Step"); axes[1].grid(alpha=0.3); axes[1].legend()
    axes[2].set_title("Val AP (PHerc1447 w062)"); axes[2].set_xlabel("Step"); axes[2].grid(alpha=0.3); axes[2].legend()
    plt.tight_layout()
    plt.savefig(WORK / "figures" / "training_curves.png", dpi=150)
    plt.close(fig)

    # 2. Side-by-side BEFORE (Zero-Shot) vs AFTER (Best Phase 2) vs Reference for held-out + val crops
    show_ids = ["test_0211_cropA", "test_0211_cropB", "test_0139_w039", "val_1447_w062_0"]
    for cid in show_ids:
        c = crops[cid]
        ref = c["ref_cont"]
        zs_d0 = np.load(WORK / "preds" / f"{cid}_zeroshot_d0.npy")
        ft_d0 = np.load(WORK / "preds" / f"{cid}_{best_variant}_d0.npy")
        ft_nm = np.load(WORK / "preds" / f"{cid}_{best_variant}_nmax.npy")
        m_zs = results["zeroshot"][cid]["d0"]
        m_ft = results["variants"][best_variant]["eval"][cid]["d0"]
        m_nm = results["variants"][best_variant]["eval"][cid]["nmax"]

        fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), dpi=150)
        ref_lbl = "Human Ink Labels" if c["ref_type"] == "human_labels" else "Official reader-v3 (2.5D)"
        axes[0].imshow(ref, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title(f"{cid}\n{ref_lbl}")
        axes[1].imshow(np.nan_to_num(zs_d0, nan=0.0), cmap="magma", vmin=0, vmax=max(0.15, float(np.nanpercentile(zs_d0, 99.5))))
        axes[1].set_title(f"BEFORE: stos zero-shot (9um)\nAUC={m_zs['roc_auc']:.3f} AP={m_zs['ap']:.3f} Dice={m_zs['best_dice']:.3f}")
        axes[2].imshow(np.nan_to_num(ft_d0, nan=0.0), cmap="magma", vmin=0, vmax=1)
        axes[2].set_title(f"AFTER: {best_variant} (d=0)\nAUC={m_ft['roc_auc']:.3f} AP={m_ft['ap']:.3f} Dice={m_ft['best_dice']:.3f}")
        axes[3].imshow(np.nan_to_num(ft_nm, nan=0.0), cmap="magma", vmin=0, vmax=1)
        axes[3].set_title(f"AFTER: {best_variant} (±1 nrm)\nAUC={m_nm['roc_auc']:.3f} AP={m_nm['ap']:.3f} Dice={m_nm['best_dice']:.3f}")
        for ax in axes:
            ax.axis("off")
        plt.suptitle(f"Phase 2 3D Ink Distillation (Native 9 um) — {cid} ({c['scroll']}, {c['px_um']} um, {c['split'].upper()})", fontsize=12)
        plt.tight_layout()
        plt.savefig(WORK / "figures" / f"before_after_{cid}.png", dpi=150)
        plt.close(fig)


def main():
    t_start = time.time()
    assert torch.cuda.is_available(), "CUDA not available!"
    device = torch.device("cuda")
    print(f"Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)

    crops = prepare_all_crops()

    # 1. Zero-shot baseline on all VAL + TEST crops (native 9 um raw)
    print("\n================ ZERO-SHOT BASELINE (stos-25.57m-linear-fs4, native 9 um) ================", flush=True)
    zs_model, _ = stos_model.load_checkpoint(CKPT_PATH, weights="teacher", device=device)
    print(f"Loaded stos config: {zs_model.config}", flush=True)
    zeroshot_res = {}
    for cid, c in crops.items():
        if c["split"] not in ("val", "test"):
            continue
        t_inf = time.time()
        p_d0, p_nm, n_win = infer_crop(zs_model, c, norm_mode="raw", device=device)
        dt = time.time() - t_inf
        m_d0 = compute_metrics(p_d0, c)
        m_nm = compute_metrics(p_nm, c)
        zeroshot_res[cid] = {"d0": m_d0, "nmax": m_nm, "n_windows": n_win, "time_s": round(dt, 2)}
        np.save(WORK / "preds" / f"{cid}_zeroshot_d0.npy", p_d0)
        np.save(WORK / "preds" / f"{cid}_zeroshot_nmax.npy", p_nm)
        print(f"  ZERO-SHOT | {cid:16s} ({c['split']:4s}) | d0 AUC={m_d0['roc_auc']:.4f} AP={m_d0['ap']:.4f} Dice={m_d0['best_dice']:.4f} r={m_d0.get('pearson_r','-')} | ±1nrm AUC={m_nm['roc_auc']:.4f} ({dt:.1f}s)", flush=True)
    del zs_model
    torch.cuda.empty_cache()

    # 2. Train 3 controlled variants
    variants_cfg = [
        ("full_zscore", "zscore", False, 2000, 4, 1.5e-4, 4.0e-5, 250, 42),
        ("full_raw",    "raw",    False, 2000, 4, 1.5e-4, 4.0e-5, 250, 43),
        ("dec_zscore",  "zscore", True,  1500, 4, 3.0e-4, 0.0,    250, 44),
    ]
    variants_res = {}
    for vname, nmode, frz, steps, bs, lr_h, lr_e, vev, seed in variants_cfg:
        variants_res[vname] = train_variant(
            vname, crops,
            norm_mode=nmode, freeze_encoder=frz, steps=steps, batch_size=bs,
            lr_head=lr_h, lr_enc=lr_e, val_every=vev, seed=seed, device=device,
        )
        torch.cuda.empty_cache()

    # Select best variant STRICTLY by VAL score (PHerc1447 w062)
    best_variant = max(variants_res.keys(), key=lambda k: variants_res[k]["best_val_score"])
    print(f"\n=== Best variant by VAL (PHerc1447 w062): {best_variant} (val_score={variants_res[best_variant]['best_val_score']:.4f}) ===", flush=True)

    # 3. Also evaluate 4-flip TTA on best_variant for held-out test crops
    best_ckpt = WORK / "checkpoints" / f"best_stos_9um_{best_variant}.pt"
    best_model, _ = stos_model.load_checkpoint(best_ckpt, weights="teacher", device=device)
    best_nmode = variants_res[best_variant]["norm_mode"]
    tta_res = {}
    for cid, c in crops.items():
        if c["split"] != "test":
            continue
        t_inf = time.time()
        p_d0, p_nm, n_win = infer_crop(best_model, c, norm_mode=best_nmode, tta_flips=True, device=device)
        dt = time.time() - t_inf
        m_d0 = compute_metrics(p_d0, c)
        m_nm = compute_metrics(p_nm, c)
        tta_res[cid] = {"d0": m_d0, "nmax": m_nm, "n_windows": n_win, "time_s": round(dt, 2)}
        np.save(WORK / "preds" / f"{cid}_{best_variant}_tta_d0.npy", p_d0)
        np.save(WORK / "preds" / f"{cid}_{best_variant}_tta_nmax.npy", p_nm)
        print(f"  TTA-4     | {cid:16s} (test) | d0 AUC={m_d0['roc_auc']:.4f} AP={m_d0['ap']:.4f} Dice={m_d0['best_dice']:.4f} r={m_d0.get('pearson_r','-')} | ±1nrm AUC={m_nm['roc_auc']:.4f} ({dt:.1f}s)", flush=True)

    results = {
        "total_runtime_s": round(time.time() - t_start, 1),
        "best_variant_by_val": best_variant,
        "zeroshot": zeroshot_res,
        "variants": variants_res,
        "best_variant_tta4_test": tta_res,
    }
    with open(WORK / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    make_figures(crops, results, best_variant)
    print(f"\nDONE! Total runtime: {results['total_runtime_s']}s. Metrics & figures saved to {WORK}", flush=True)


if __name__ == "__main__":
    main()
