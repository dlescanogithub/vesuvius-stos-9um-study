#!/usr/bin/env python3
"""
Phase 2 v2: Calibrated-Target 3D Ink Distillation (reader-v3 -> stos-25.57m-linear-fs4)
Key upgrades from Run 1 diagnosis:
  1. Calibrate reader-v3 targets to true [0, 1]: background floor (~68/255) -> 0.0, ink (>=185/255) -> 1.0,
     with confidence weighting (1.0 on clear bg <85 or clear ink >155, 0.25 on ambiguous 85..155).
  2. Pure weighted BCEWithLogitsLoss (pos_weight=2.0) — no blurry SoftDice, preserves sharp stroke contrast.
  3. EMA teacher weights (decay=0.995) + gentle encoder LR (1.5e-5) + raw [0, 1] CT matching stos stem.
  4. Compare 3 clean variants:
       - cal_1x_dec_raw  (native 9 um, frozen encoder, decoder+head only)
       - cal_1x_full_raw (native 9 um, gentle full fine-tune)
       - cal_2x_full_raw (2.0x trilinear -> ~4.5 um, 18 um feature grid, gentle full fine-tune)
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
WORK = Path(os.environ.get("WORK_DIR", "./work_p2_v2"))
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
    {"id": "val_1447_w062_0", "seg": "PHerc1447_w062", "split": "val", "r0": 1536, "c0": 2048, "size": 512},
    {"id": "val_1447_w062_1", "seg": "PHerc1447_w062", "split": "val", "r0": 2048, "c0": 3584, "size": 512},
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


def calibrate_reader_v3(rv_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Map reader-v3 uint8 predictions (where non-ink papyrus sits at ~55-75 and ink sits at 150-220)
    to clean [0, 1] soft probabilities + confidence weights.
    """
    rv = rv_u8.astype(np.float32)
    lo = max(75.0, float(np.percentile(rv[rv > 10], 35))) if (rv > 10).any() else 75.0
    hi = 185.0
    y_cal = np.clip((rv - lo) / max(hi - lo, 20.0), 0.0, 1.0).astype(np.float32)
    # High confidence on clear background (< lo + 10) or clear ink (> 155), lower weight on uncertain border
    w_conf = np.where((rv <= lo + 10.0) | (rv >= 155.0), 1.0, 0.25).astype(np.float32)
    return y_cal, w_conf


def prepare_all_crops() -> dict[str, dict]:
    print("=== Preparing 15 crops (calibrated reader-v3 targets) ===", flush=True)
    seg_cache = {}
    zarr_cache = {}
    loaded = {}

    for c in CROPS:
        cid = c["id"]
        seg_name = c["seg"]
        src = SEG_SOURCES[seg_name]
        r0, c0, sz = c["r0"], c["c0"], c["size"]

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
                urllib.request.urlretrieve(f"{S3}/{src['ref_path']}", rp)
            if seg_name not in seg_cache:
                seg_cache[seg_name] = np.array(Image.open(rp))
            rv = seg_cache[seg_name][r0 : r0 + sz, c0 : c0 + sz]
            ref_cont = rv.astype(np.float32) / 255.0
            ref_bin = rv > 160
            y_cal, w_conf = calibrate_reader_v3(rv)
            eval_mask_extra = np.ones((sz, sz), dtype=bool)
        else:
            ink_crop = np.load(WORK / "data" / "PHerc0139" / "ink_crop.npy")[:sz, :sz]
            sup_crop = np.load(WORK / "data" / "PHerc0139" / "sup_crop.npy")[:sz, :sz]
            ref_bin = ink_crop > 0
            ref_cont = ref_bin.astype(np.float32)
            y_cal = ref_cont.copy()
            w_conf = (sup_crop > 0).astype(np.float32)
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
            bz1, by1, bx1 = bz0 + ct_sub.shape[0], by0 + ct_sub.shape[1], bx0 + ct_sub.shape[2]
        else:
            if src["volume"] not in zarr_cache:
                zarr_cache[src["volume"]] = open_s3_zarr_level0(src["volume"])
            arr = zarr_cache[src["volume"]]
            bz1, by1, bx1 = min(bz1, arr.shape[0]), min(by1, arr.shape[1]), min(bx1, arr.shape[2])
            t0 = time.time()
            raw = np.asarray(arr[bz0:bz1, by0:by1, bx0:bx1])
            if raw.dtype == np.uint8:
                ct_sub = raw.astype(np.float32) / 255.0
            elif raw.dtype == np.uint16:
                ct_sub = raw.astype(np.float32) / 65535.0
            else:
                ct_sub = raw.astype(np.float32)
            np.save(sub_cache, ct_sub)
            print(f"  Fetched {cid:16s} ({src['scroll']} {src['px_um']}um) shape={ct_sub.shape} y_cal_mean={y_cal[valid_hw].mean():.3f} ink>160={ref_bin[eval_mask].mean():.3f} ({time.time()-t0:.1f}s)", flush=True)

        pts_local = pts_zyx.copy()
        pts_local[..., 0] -= bz0
        pts_local[..., 1] -= by0
        pts_local[..., 2] -= bx0

        pts_flat = pts_local[valid_hw]
        nrm_flat = normals_zyx[valid_hw]
        tgt_flat = y_cal[valid_hw]
        w_flat = w_conf[valid_hw]
        pos_idx = np.flatnonzero(tgt_flat > 0.65)

        loaded[cid] = {
            "id": cid, "split": c["split"], "scroll": src["scroll"], "px_um": src["px_um"],
            "ref_type": src["ref_type"],
            "ct": ct_sub, "valid_ct": ct_sub > 0.005,
            "pts_local": pts_local, "valid_hw": valid_hw, "eval_mask": eval_mask,
            "normals": normals_zyx, "ref_cont": ref_cont, "ref_bin": ref_bin,
            "pts_flat": pts_flat, "nrm_flat": nrm_flat, "tgt_flat": tgt_flat, "w_flat": w_flat,
            "pos_idx": pos_idx,
        }
        np.save(WORK / "preds" / f"{cid}_ref.npy", ref_cont)

    seg_cache.clear()
    print(f"Loaded all {len(loaded)} crops cleanly.", flush=True)
    return loaded


def sample_train_view(crop: dict, rng: np.random.Generator, side: int = 128, upsample: float = 1.0, max_pts: int = 4096):
    """
    Sample a native cube of size (side / upsample)^3 from 9um CT, returning points & normals in upsampled [0, side) coords.
    For upsample=2.0, extracts 64^3 native voxels -> will be trilinearly upsampled to 128^3 on GPU!
    """
    ct = crop["ct"]
    Dz, Dy, Dx = ct.shape
    pts_all = crop["pts_flat"]
    nrm_all = crop["nrm_flat"]
    tgt_all = crop["tgt_flat"]
    w_all = crop["w_flat"]

    raw_side = int(round(side / upsample))  # 128 for 1x, 64 for 2x
    if len(crop["pos_idx"]) > 0 and rng.random() < 0.55:
        center_i = int(rng.choice(crop["pos_idx"]))
    else:
        center_i = int(rng.integers(0, len(pts_all)))
    jitter = 24.0 / upsample
    cp = pts_all[center_i] + rng.uniform(-jitter, jitter, size=3)

    oz = int(np.floor(cp[0] - raw_side / 2.0))
    oy = int(np.floor(cp[1] - raw_side / 2.0))
    ox = int(np.floor(cp[2] - raw_side / 2.0))

    win = np.zeros((raw_side, raw_side, raw_side), dtype=np.float32)
    sz0, sy0, sx0 = max(0, oz), max(0, oy), max(0, ox)
    sz1, sy1, sx1 = min(Dz, oz + raw_side), min(Dy, oy + raw_side), min(Dx, ox + raw_side)
    if sz1 > sz0 and sy1 > sy0 and sx1 > sx0:
        win[sz0 - oz : sz1 - oz, sy0 - oy : sy1 - oy, sx0 - ox : sx1 - ox] = ct[sz0:sz1, sy0:sy1, sx0:sx1]
    val = win > 0.005

    rel = (pts_all - np.array([oz, oy, ox], dtype=np.float32)) * upsample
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
    nrm = (nrm_all[idx] * upsample).copy()
    tgt = tgt_all[idx].copy()
    wt = w_all[idx].copy()

    # Exact 3D geometric symmetries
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

    return np.ascontiguousarray(win), np.ascontiguousarray(val), pts, nrm, tgt, wt


def augment_intensity_raw(ct_BDHW: torch.Tensor, val_BDHW: torch.Tensor) -> torch.Tensor:
    B = ct_BDHW.shape[0]
    device = ct_BDHW.device
    scale = torch.empty((B, 1, 1, 1), device=device).uniform_(0.85, 1.15)
    shift = torch.empty((B, 1, 1, 1), device=device).uniform_(-0.04, 0.04)
    gamma = torch.empty((B, 1, 1, 1), device=device).uniform_(0.85, 1.15)
    noise = torch.randn_like(ct_BDHW) * 0.012
    out = (ct_BDHW.clamp(1e-4, 1.0) ** gamma) * scale + shift + noise
    return torch.where(val_BDHW, out.clamp(0.0, 1.0), 0.0)


def weighted_bce(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, pos_weight: float = 2.0) -> torch.Tensor:
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    loss_q = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw, reduction="none")
    return (loss_q * weights).sum() / weights.sum().clamp(min=1e-6)


def infer_crop(
    model,
    crop: dict,
    *,
    upsample_factor: float = 1.0,
    step: int = 64,
    batch_size: int = 12,
    tta_flips: bool = False,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact sliding-window inference on surface with on-the-fly GPU trilinear upsampling."""
    side = model.config.view_side
    stride = model.config.field_stride
    reach = float(side - stride)

    ct_gpu = torch.from_numpy(crop["ct"]).to(device)
    val_gpu = torch.from_numpy(crop["valid_ct"]).to(device)
    Dz, Dy, Dx = ct_gpu.shape
    valid_hw = crop["valid_hw"]
    H, W = valid_hw.shape

    pts_p3 = crop["pts_local"][valid_hw] * upsample_factor
    nrm_p3 = crop["normals"][valid_hw] * upsample_factor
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
    base_1d = torch.arange(side, dtype=torch.float32, device=device)
    ct_5d = ct_gpu[None, None]
    val_5d = val_gpu[None, None].float()
    flip_configs = [()] if not tta_flips else [(), (1,), (2,), (3,)]

    model.eval()
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            bw = windows[i : i + batch_size]
            B = len(bw)
            origins = bw * step

            if upsample_factor == 1.0:
                ct_BDHW = torch.zeros((B, side, side, side), dtype=torch.float32, device=device)
                val_BDHW = torch.zeros((B, side, side, side), dtype=torch.bool, device=device)
                for k in range(B):
                    oz, oy, ox = int(origins[k, 0]), int(origins[k, 1]), int(origins[k, 2])
                    sz0, sy0, sx0 = max(0, oz), max(0, oy), max(0, ox)
                    sz1, sy1, sx1 = min(Dz, oz + side), min(Dy, oy + side), min(Dx, ox + side)
                    if sz1 > sz0 and sy1 > sy0 and sx1 > sx0:
                        ct_BDHW[k, sz0 - oz : sz1 - oz, sy0 - oy : sy1 - oy, sx0 - ox : sx1 - ox] = ct_gpu[sz0:sz1, sy0:sy1, sx0:sx1]
                        val_BDHW[k, sz0 - oz : sz1 - oz, sy0 - oy : sy1 - oy, sx0 - ox : sx1 - ox] = val_gpu[sz0:sz1, sy0:sy1, sx0:sx1]
            else:
                ct_list, val_list = [], []
                for k in range(B):
                    oz, oy, ox = float(origins[k, 0]), float(origins[k, 1]), float(origins[k, 2])
                    gz = (oz + base_1d) / upsample_factor
                    gy = (oy + base_1d) / upsample_factor
                    gx = (ox + base_1d) / upsample_factor
                    nz = 2.0 * gz / max(Dz - 1, 1) - 1.0
                    ny = 2.0 * gy / max(Dy - 1, 1) - 1.0
                    nx = 2.0 * gx / max(Dx - 1, 1) - 1.0
                    ZZ, YY, XX = torch.meshgrid(nz, ny, nx, indexing="ij")
                    grid = torch.stack([XX, YY, ZZ], dim=-1)[None]
                    c_win = F.grid_sample(ct_5d, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
                    v_win = F.grid_sample(val_5d, grid, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0] > 0.5
                    ct_list.append(torch.where(v_win, c_win, 0.0))
                    val_list.append(v_win)
                ct_BDHW = torch.stack(ct_list, dim=0)
                val_BDHW = torch.stack(val_list, dim=0)

            if not val_BDHW.any():
                continue

            sp_V = torch.ones((B,), dtype=torch.float64, device=device)
            field_acc = None
            for fdims in flip_configs:
                c_in = torch.flip(ct_BDHW, dims=fdims) if fdims else ct_BDHW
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
    with np.errstate(all="ignore"):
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


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float):
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.mul_(decay).add_(p, alpha=1.0 - decay)


def train_variant(
    variant_name: str,
    crops: dict[str, dict],
    *,
    upsample: float,
    freeze_encoder: bool,
    steps: int,
    batch_size: int,
    lr_head: float,
    lr_enc: float,
    val_every: int,
    seed: int,
    device: torch.device,
) -> dict:
    print(f"\n================ TRAIN V2: {variant_name} (upsample={upsample}x, freeze_enc={freeze_encoder}, steps={steps}) ================", flush=True)
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model, _ = stos_model.load_checkpoint(CKPT_PATH, weights="teacher", device=device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad = False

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
    warmup = max(80, steps // 15)

    def lr_lambda(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / float(warmup)
        prog = float(step_i - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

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
        wins, vals, pts_list, nrm_list, tgt_list, wt_list = [], [], [], [], [], []
        attempts = 0
        while len(wins) < batch_size and attempts < batch_size * 8:
            attempts += 1
            sc_name = scroll_names[int(rng.integers(0, len(scroll_names)))]
            crop = train_by_scroll[sc_name][int(rng.integers(0, len(train_by_scroll[sc_name])))]
            samp = sample_train_view(crop, rng, side=side, upsample=upsample, max_pts=4096)
            if samp is None:
                continue
            w, v, p, n, t, wt = samp
            wins.append(w); vals.append(v); pts_list.append(p); nrm_list.append(n); tgt_list.append(t); wt_list.append(wt)

        ct_t = torch.from_numpy(np.stack(wins, axis=0)).to(device)
        val_t = torch.from_numpy(np.stack(vals, axis=0)).to(device)
        if upsample != 1.0:
            ct_t = F.interpolate(ct_t[:, None], size=(side, side, side), mode="trilinear", align_corners=False)[:, 0]
            val_t = F.interpolate(val_t[:, None].float(), size=(side, side, side), mode="nearest")[:, 0] > 0.5
        ct_in = augment_intensity_raw(ct_t, val_t)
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
            wt = torch.from_numpy(wt_list[k]).to(device)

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

            losses.append(0.6 * weighted_bce(l0, tg, wt) + 0.4 * weighted_bce(lmax, tg, wt))

        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema_decay = min(0.995, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, model, ema_decay)

        running_loss += float(loss.item())
        loss_cnt += 1

        if step % val_every == 0 or step == steps:
            avg_loss = running_loss / max(1, loss_cnt)
            running_loss, loss_cnt = 0.0, 0
            val_aucs, val_aps, val_dices = [], [], []
            for vc in val_crops:
                p_d0, _, _ = infer_crop(ema_model, vc, upsample_factor=upsample, device=device)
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
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            print(f"  [{variant_name}] step={step:4d}/{steps} loss={avg_loss:.4f} val_auc={mean_auc:.4f} val_ap={mean_ap:.4f} val_dice={mean_dice:.4f} ({rec['elapsed_s']}s){mark}", flush=True)

    assert best_state is not None
    ema_model.load_state_dict(best_state)
    ema_model.to(device).eval()

    ckpt_out = WORK / "checkpoints" / f"best_stos_9um_{variant_name}.pt"
    raw_orig = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    save_obj = {
        "settings": raw_orig["settings"],
        "teacher": best_state,
        "phase2_meta": {
            "variant": variant_name, "upsample": upsample, "freeze_encoder": freeze_encoder,
            "steps": steps, "best_step": best_step, "best_val_score": round(best_val_score, 4),
            "target_calibration": "lo=max(75,p35),hi=185,conf_weights=(1.0,0.25),pos_weight=2.0,ema=0.995",
        },
    }
    torch.save(save_obj, ckpt_out)

    eval_results = {}
    for cid, c in crops.items():
        if c["split"] not in ("val", "test"):
            continue
        t_inf = time.time()
        p_d0, p_nm, n_win = infer_crop(ema_model, c, upsample_factor=upsample, device=device)
        dt = time.time() - t_inf
        m_d0 = compute_metrics(p_d0, c)
        m_nm = compute_metrics(p_nm, c)
        eval_results[cid] = {"d0": m_d0, "nmax": m_nm, "n_windows": n_win, "time_s": round(dt, 2)}
        np.save(WORK / "preds" / f"{cid}_{variant_name}_d0.npy", p_d0)
        np.save(WORK / "preds" / f"{cid}_{variant_name}_nmax.npy", p_nm)
        print(f"  EVAL {variant_name:16s} | {cid:16s} ({c['split']:4s}) | d0 AUC={m_d0['roc_auc']:.4f} AP={m_d0['ap']:.4f} Dice={m_d0['best_dice']:.4f} r={m_d0.get('pearson_r','-')} | ±1nrm AUC={m_nm['roc_auc']:.4f} AP={m_nm['ap']:.4f} ({dt:.1f}s)", flush=True)

    return {
        "variant": variant_name, "upsample": upsample, "freeze_encoder": freeze_encoder,
        "steps": steps, "best_step": best_step, "best_val_score": round(best_val_score, 4),
        "train_time_s": round(time.time() - t0, 1), "history": history, "eval": eval_results,
    }


def make_figures(crops: dict[str, dict], results: dict, best_variant: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150)
    for vname, vres in results["variants"].items():
        hist = vres["history"]
        xs = [h["step"] for h in hist]
        axes[0].plot(xs, [h["train_loss"] for h in hist], marker="o", label=vname)
        axes[1].plot(xs, [h["val_auc"] for h in hist], marker="o", label=vname)
        axes[2].plot(xs, [h["val_ap"] for h in hist], marker="o", label=vname)
    zs_val_auc = np.mean([results["zeroshot_1x"][k]["d0"]["roc_auc"] for k in ("val_1447_w062_0", "val_1447_w062_1")])
    zs_val_ap = np.mean([results["zeroshot_1x"][k]["d0"]["ap"] for k in ("val_1447_w062_0", "val_1447_w062_1")])
    axes[1].axhline(zs_val_auc, color="black", linestyle="--", alpha=0.6, label=f"zero-shot 1x ({zs_val_auc:.3f})")
    axes[2].axhline(zs_val_ap, color="black", linestyle="--", alpha=0.6, label=f"zero-shot 1x ({zs_val_ap:.3f})")
    axes[0].set_title("Calibrated Weighted BCE Loss"); axes[0].set_xlabel("Step"); axes[0].grid(alpha=0.3); axes[0].legend()
    axes[1].set_title("Val ROC-AUC (PHerc1447 w062)"); axes[1].set_xlabel("Step"); axes[1].grid(alpha=0.3); axes[1].legend()
    axes[2].set_title("Val AP (PHerc1447 w062)"); axes[2].set_xlabel("Step"); axes[2].grid(alpha=0.3); axes[2].legend()
    plt.tight_layout()
    plt.savefig(WORK / "figures" / "training_curves_v2.png", dpi=150)
    plt.close(fig)

    show_ids = ["test_0211_cropA", "test_0211_cropB", "test_0139_w039", "val_1447_w062_0"]
    for cid in show_ids:
        c = crops[cid]
        ref = c["ref_cont"]
        zs_d0 = np.load(WORK / "preds" / f"{cid}_zeroshot_1x_d0.npy")
        ft_d0 = np.load(WORK / "preds" / f"{cid}_{best_variant}_d0.npy")
        ft_nm = np.load(WORK / "preds" / f"{cid}_{best_variant}_nmax.npy")
        m_zs = results["zeroshot_1x"][cid]["d0"]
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
        plt.suptitle(f"Phase 2 v2 Calibrated 3D Ink Distillation — {cid} ({c['scroll']}, {c['px_um']} um, {c['split'].upper()})", fontsize=12)
        plt.tight_layout()
        plt.savefig(WORK / "figures" / f"before_after_{cid}.png", dpi=150)
        plt.close(fig)


def main():
    t_start = time.time()
    assert torch.cuda.is_available(), "CUDA not available!"
    device = torch.device("cuda")
    print(f"Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)

    crops = prepare_all_crops()

    # Zero-shot baselines (1.0x and 2.0x)
    print("\n================ ZERO-SHOT BASELINES (1x & 2x) ================", flush=True)
    zs_model, _ = stos_model.load_checkpoint(CKPT_PATH, weights="teacher", device=device)
    zs_1x, zs_2x = {}, {}
    for cid, c in crops.items():
        if c["split"] not in ("val", "test"):
            continue
        p1_d0, p1_nm, nw1 = infer_crop(zs_model, c, upsample_factor=1.0, device=device)
        m1_d0, m1_nm = compute_metrics(p1_d0, c), compute_metrics(p1_nm, c)
        zs_1x[cid] = {"d0": m1_d0, "nmax": m1_nm, "n_windows": nw1}
        np.save(WORK / "preds" / f"{cid}_zeroshot_1x_d0.npy", p1_d0)
        p2_d0, p2_nm, nw2 = infer_crop(zs_model, c, upsample_factor=2.0, device=device)
        m2_d0, m2_nm = compute_metrics(p2_d0, c), compute_metrics(p2_nm, c)
        zs_2x[cid] = {"d0": m2_d0, "nmax": m2_nm, "n_windows": nw2}
        print(f"  ZS-1x | {cid:16s} | AUC={m1_d0['roc_auc']:.4f} AP={m1_d0['ap']:.4f} Dice={m1_d0['best_dice']:.4f} || ZS-2x | AUC={m2_d0['roc_auc']:.4f} AP={m2_d0['ap']:.4f} Dice={m2_d0['best_dice']:.4f}", flush=True)
    del zs_model
    torch.cuda.empty_cache()

    variants_cfg = [
        ("cal_1x_dec_raw",  1.0, True,  1500, 4, 2.0e-4, 0.0,    250, 101),
        ("cal_1x_full_raw", 1.0, False, 2000, 4, 1.0e-4, 1.5e-5, 250, 102),
        ("cal_2x_full_raw", 2.0, False, 2000, 4, 1.0e-4, 1.5e-5, 250, 103),
    ]
    variants_res = {}
    for vname, up, frz, steps, bs, lr_h, lr_e, vev, seed in variants_cfg:
        variants_res[vname] = train_variant(
            vname, crops,
            upsample=up, freeze_encoder=frz, steps=steps, batch_size=bs,
            lr_head=lr_h, lr_enc=lr_e, val_every=vev, seed=seed, device=device,
        )
        torch.cuda.empty_cache()

    best_variant = max(variants_res.keys(), key=lambda k: variants_res[k]["best_val_score"])
    print(f"\n=== Best V2 variant by VAL (PHerc1447 w062): {best_variant} (val_score={variants_res[best_variant]['best_val_score']:.4f}) ===", flush=True)

    # 4-flip TTA on best variant
    best_ckpt = WORK / "checkpoints" / f"best_stos_9um_{best_variant}.pt"
    best_model, _ = stos_model.load_checkpoint(best_ckpt, weights="teacher", device=device)
    best_up = variants_res[best_variant]["upsample"]
    tta_res = {}
    for cid, c in crops.items():
        if c["split"] != "test":
            continue
        t_inf = time.time()
        p_d0, p_nm, nw = infer_crop(best_model, c, upsample_factor=best_up, tta_flips=True, device=device)
        dt = time.time() - t_inf
        m_d0, m_nm = compute_metrics(p_d0, c), compute_metrics(p_nm, c)
        tta_res[cid] = {"d0": m_d0, "nmax": m_nm, "n_windows": nw, "time_s": round(dt, 2)}
        np.save(WORK / "preds" / f"{cid}_{best_variant}_tta_d0.npy", p_d0)
        np.save(WORK / "preds" / f"{cid}_{best_variant}_tta_nmax.npy", p_nm)
        print(f"  TTA-4 | {cid:16s} (test) | d0 AUC={m_d0['roc_auc']:.4f} AP={m_d0['ap']:.4f} Dice={m_d0['best_dice']:.4f} r={m_d0.get('pearson_r','-')} | ±1nrm AUC={m_nm['roc_auc']:.4f} ({dt:.1f}s)", flush=True)

    results = {
        "total_runtime_s": round(time.time() - t_start, 1),
        "best_variant_by_val": best_variant,
        "zeroshot_1x": zs_1x,
        "zeroshot_2x": zs_2x,
        "variants": variants_res,
        "best_variant_tta4_test": tta_res,
    }
    with open(WORK / "metrics_v2.json", "w") as f:
        json.dump(results, f, indent=2)

    make_figures(crops, results, best_variant)
    print(f"\nDONE V2! Total runtime: {results['total_runtime_s']}s.", flush=True)


if __name__ == "__main__":
    main()
