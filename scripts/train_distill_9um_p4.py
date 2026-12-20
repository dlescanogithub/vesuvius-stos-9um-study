#!/usr/bin/env python3
"""
Phase 4: Two-Stage Sharp 3D Ink Distillation at ~9 um (2x trilinear -> ~4.5 um).

Fixes the three exact root causes of blur/high-background diagnosed in Phase 3 & CPU check:
  1. Natural probability calibration: pos_weight = 1.0 (no inflated bias -> background p50 stays near 0).
  2. Strict d=0 surface supervision (no +-1 voxel normal dilation in training targets).
  3. Masked high-confidence binarized teacher targets on GP scrolls (gray halo weight = 0.0)
     + exact binary 0/1 human labels (weight = 1.0) on PHerc0139 (w040/w041/w044).
  4. Preserve stos's pre-trained sharp stroke detectors: gentler LR + explicit L2 anchor
     toward pre-trained stos weights (lambda = 1e-4, AdamW weight_decay = 0.0).

Two sequential stages in one pod session (~25-35 min on SECURE A40):
  - Stage 1 (p4_stage1_sharp_hybrid, 1800 steps):
      50% human binary labels + 50% masked high-conf GP consensus,
      strict d=0, BCE(pos_weight=1.0) + 0.5 * SoftDice + L2 anchor, EMA.
  - Stage 2 (p4_stage2_human_sharpen, 700 steps from Stage 1 best):
      0.3x LR, 80% human binary labels + 20% masked high-conf GP consensus,
      strict d=0, BCE(pos_weight=1.0) + 0.5 * SoftDice + 0.25 * 2D Sobel Edge Loss + L2 anchor, EMA.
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
WORK = Path(os.environ.get("WORK_DIR", "./work_p4"))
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
        "ref_type": "consensus_2t",
        "rv3": "PHerc1447/segments/20260928183143-w058/ink-detection/PHerc1447-20260928183143-8.64um-1.2m-116keV-volume-20250521151220-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc1447/segments/20260928183143-w058/ink-detection/PHerc1447-20260928183143-8.64um-1.2m-116keV-volume-20250521151220-20261117205746-argus-v3-tile384-stride192.tif",
    },
    "PHerc1447_w060": {
        "scroll": "PHerc1447", "px_um": 8.640,
        "volume": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc1447/segments/20260928183144-w060/mesh/20260928183144-on-20250521151220-8.64um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc1447/segments/20260928183144-w060/ink-detection/PHerc1447-20260928183144-8.64um-1.2m-116keV-volume-20250521151220-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc1447/segments/20260928183144-w060/ink-detection/PHerc1447-20260928183144-8.64um-1.2m-116keV-volume-20250521151220-20261117205746-argus-v3-tile384-stride192.tif",
    },
    "PHerc1447_w062": {
        "scroll": "PHerc1447", "px_um": 8.640,
        "volume": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc1447/segments/20260928183145-w062/mesh/20260928183145-on-20250521151220-8.64um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc1447/segments/20260928183145-w062/ink-detection/PHerc1447-20260928183145-8.64um-1.2m-116keV-volume-20250521151220-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc1447/segments/20260928183145-w062/ink-detection/PHerc1447-20260928183145-8.64um-1.2m-116keV-volume-20250521151220-20261117205746-argus-v3-tile384-stride192.tif",
    },
    "PHerc0841_w00": {
        "scroll": "PHerc0841", "px_um": 9.366,
        "volume": "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc0841/segments/20260220213127-w00/ink-detection/PHerc0841-20260220213127-9.366um-1.2m-113keV-volume-20250821151531-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc0841/segments/20260220213127-w00/ink-detection/PHerc0841-20260220213127-9.366um-1.2m-113keV-volume-20250821151531-20261117205746-argus-v3-tile384-stride192.tif",
    },
    "PHerc0841_s1": {
        "scroll": "PHerc0841", "px_um": 9.366,
        "volume": "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/mesh/20260220214732-on-20250821151531-9.366um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/ink-detection/PHerc0841-20260220214732-9.366um-1.2m-113keV-volume-20250821151531-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/ink-detection/PHerc0841-20260220214732-9.366um-1.2m-113keV-volume-20250821151531-20261117205746-argus-v3-tile384-stride192.tif",
    },
    "PHerc0841_s2": {
        "scroll": "PHerc0841", "px_um": 9.366,
        "volume": "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/mesh/20260221022814-on-20250821151531-9.366um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/ink-detection/PHerc0841-20260221022814-9.366um-1.2m-113keV-volume-20250821151531-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/ink-detection/PHerc0841-20260221022814-9.366um-1.2m-113keV-volume-20250821151531-20261117205746-argus-v3-tile384-stride192.tif",
    },
    "PHerc0800_s0": {
        "scroll": "PHerc0800", "px_um": 8.640,
        "volume": "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc0800/segments/20251028213516-auto_grown_20251028213516907/mesh/20251028213516-on-20250521135224-8.64um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc0800/segments/20251028213516-auto_grown_20251028213516907/ink-detection/PHerc0800-20251028213516-8.64um-1.2m-116keV-volume-20250521135224-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc0800/segments/20251028213516-auto_grown_20251028213516907/ink-detection/PHerc0800-20251028213516-8.64um-1.2m-116keV-volume-20250521135224-20261117205746-argus-v3-tile384-stride192.tif",
    },
    "PHerc0800_s1": {
        "scroll": "PHerc0800", "px_um": 8.640,
        "volume": "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc0800/segments/20251028220042-auto_grown_20251028220042762/mesh/20251028220042-on-20250521135224-8.64um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc0800/segments/20251028220042-auto_grown_20251028220042762/ink-detection/PHerc0800-20251028220042-8.64um-1.2m-116keV-volume-20250521135224-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc0800/segments/20251028220042-auto_grown_20251028220042762/ink-detection/PHerc0800-20251028220042-8.64um-1.2m-116keV-volume-20250521135224-20261117205746-argus-v3-tile384-stride192.tif",
    },
    "PHerc0800_s2": {
        "scroll": "PHerc0800", "px_um": 8.640,
        "volume": "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc0800/segments/20251028220955-auto_grown_20251028220955262/mesh/20251028220955-on-20250521135224-8.64um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc0800/segments/20251028220955-auto_grown_20251028220955262/ink-detection/PHerc0800-20251028220955-8.64um-1.2m-116keV-volume-20250521135224-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc0800/segments/20251028220955-auto_grown_20251028220955262/ink-detection/PHerc0800-20251028220955-8.64um-1.2m-116keV-volume-20250521151220-20261117205746-argus-v3-tile384-stride192.tif".replace("20250521151220", "20250521135224"),
    },
    "PHerc0139_w040": {
        "scroll": "PHerc0139", "px_um": 9.362,
        "volume": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0139/segments/20250831000000-w040_2025083102/mesh/20250831000000-on-20250728140407-9.362um.tifxyz",
        "ref_type": "human_labels",
    },
    "PHerc0139_w041": {
        "scroll": "PHerc0139", "px_um": 9.362,
        "volume": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0139/segments/20260108000000-w041_2026010816/mesh/20260108000000-on-20250728140407-9.362um.tifxyz",
        "ref_type": "human_labels",
    },
    "PHerc0139_w044": {
        "scroll": "PHerc0139", "px_um": 9.362,
        "volume": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0139/segments/20260115000000-w044_2026011522/mesh/20260115000000-on-20250728140407-9.362um.tifxyz",
        "ref_type": "human_labels",
    },
    "PHerc0139_w035": {
        "scroll": "PHerc0139", "px_um": 9.362,
        "volume": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0139/segments/20260317000000-w035_2026031718/mesh/20260317000000-on-20250728140407-9.362um.tifxyz",
        "ref_type": "human_labels",
    },
    "PHerc0211_test": {
        "scroll": "PHerc0211", "px_um": 9.362,
        "volume": "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz",
        "ref_type": "reader_v3",
        "rv3": "PHerc0211/segments/20261028201525-crop1711-lines123-v9/ink-detection/PHerc0211-20261028201525-9.362um-1.2m-113keV-volume-20250821151803-20261019111505-reader-v3-tile384-stride192.tif",
    },
    "PHerc0139_w039": {
        "scroll": "PHerc0139", "px_um": 9.362,
        "volume": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0139/segments/20260302000000-w039_2026030210/mesh/20260302000000-on-20250728140407-9.362um.tifxyz",
        "ref_type": "human_labels",
    },
}


def open_s3_zarr_level0(rel_path: str):
    url = f"{S3}/{rel_path.rstrip('/')}/0"
    last_err = None
    for attempt in range(5):
        try:
            store = fsspec.get_mapper(url)
            return zarr.open(store, mode="r")
        except Exception as e:
            last_err = e
            print(f"  [retry {attempt+1}/5] open_s3_zarr_level0({rel_path}): {e}", flush=True)
            time.sleep(2.0 * (attempt + 1))
    raise last_err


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


def calibrate_consensus_2t_sharp(rv_u8: np.ndarray, av_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calibrate reader-v3 and argus-v3, then build MASKED HIGH-CONFIDENCE BINARIZED targets:
      - clear background: y_cons <= 0.15 (and both teachers <= 0.22) -> target 0.0, weight 1.0
      - clear ink:        y_cons >= 0.55 (and both teachers >= 0.45) -> target 1.0, weight 1.0
      - gray halo:        everything in between -> weight 0.0 (masked out of loss!)
    Returns (y_cons_cont, y_bin_target, w_mask).
    """
    rv = rv_u8.astype(np.float32)
    av = av_u8.astype(np.float32)
    lo_r = max(72.0, float(np.percentile(rv[rv > 10], 35))) if (rv > 10).any() else 72.0
    lo_a = max(48.0, float(np.percentile(av[av > 10], 35))) if (av > 10).any() else 48.0
    y_r = np.clip((rv - lo_r) / max(185.0 - lo_r, 20.0), 0.0, 1.0)
    y_a = np.clip((av - lo_a) / max(220.0 - lo_a, 25.0), 0.0, 1.0)
    y_cons = np.sqrt(y_r * y_a).astype(np.float32)

    clear_bg = (y_cons <= 0.15) & (y_r <= 0.22) & (y_a <= 0.22)
    clear_ink = (y_cons >= 0.55) & (y_r >= 0.45) & (y_a >= 0.45)
    y_sharp = np.where(clear_ink, 1.0, 0.0).astype(np.float32)
    w_sharp = np.where(clear_bg | clear_ink, 1.0, 0.0).astype(np.float32)
    return y_cons, y_sharp, w_sharp


def prepare_all_crops(crops_list: list[dict]) -> dict[str, dict]:
    print(f"=== Preparing {len(crops_list)} crops (Phase 4: masked high-conf GP + exact binary human) ===", flush=True)
    seg_cache_rv = {}
    seg_cache_av = {}
    zarr_cache = {}
    loaded = {}

    for c in crops_list:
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

        if src["ref_type"] == "consensus_2t":
            rp = sdir / "rv3.tif"
            ap = sdir / "av3.tif"
            if not rp.exists():
                urllib.request.urlretrieve(f"{S3}/{src['rv3']}", rp)
            if not ap.exists():
                urllib.request.urlretrieve(f"{S3}/{src['av3']}", ap)
            if seg_name not in seg_cache_rv:
                seg_cache_rv[seg_name] = np.array(Image.open(rp))
                seg_cache_av[seg_name] = np.array(Image.open(ap))
            rv = seg_cache_rv[seg_name][r0 : r0 + sz, c0 : c0 + sz]
            av = seg_cache_av[seg_name][r0 : r0 + sz, c0 : c0 + sz]
            y_cons, y_sharp, w_sharp = calibrate_consensus_2t_sharp(rv, av)
            ref_cont = y_cons.copy()
            ref_bin = (rv > 155) & (av > 155)  # Exact Phase 3 val definition!
            eval_mask_extra = np.ones((sz, sz), dtype=bool)
            is_human = False
        elif src["ref_type"] == "reader_v3":
            rp = sdir / "rv3.tif"
            if not rp.exists():
                urllib.request.urlretrieve(f"{S3}/{src['rv3']}", rp)
            if seg_name not in seg_cache_rv:
                seg_cache_rv[seg_name] = np.array(Image.open(rp))
            rv = seg_cache_rv[seg_name][r0 : r0 + sz, c0 : c0 + sz]
            ref_cont = rv.astype(np.float32) / 255.0
            ref_bin = rv > 160  # Exact Phase 1/2/3 test definition!
            y_sharp = ref_bin.astype(np.float32)
            w_sharp = np.ones((sz, sz), dtype=np.float32)
            eval_mask_extra = np.ones((sz, sz), dtype=bool)
            is_human = False
        else:
            if cid == "test_0139_w039":
                ink_crop = np.load(WORK / "data" / "PHerc0139" / "ink_crop.npy")[:sz, :sz]
                sup_crop = np.load(WORK / "data" / "PHerc0139" / "sup_crop.npy")[:sz, :sz]
            else:
                ink_crop = np.load(WORK / "human_crops" / f"{cid}_ink.npy")[:sz, :sz]
                sup_crop = np.load(WORK / "human_crops" / f"{cid}_sup.npy")[:sz, :sz]
            ref_bin = ink_crop > 0
            ref_cont = ref_bin.astype(np.float32)
            y_sharp = ref_cont.copy()
            w_sharp = np.where(sup_crop > 0, 1.0, 0.0).astype(np.float32)  # Exact weight 1.0!
            eval_mask_extra = sup_crop > 0
            is_human = True

        pts_zyx, valid_hw, normals_zyx = load_tifxyz_crop(tdir, r0, c0, sz)
        eval_mask = valid_hw & eval_mask_extra
        train_mask = eval_mask & (w_sharp > 0.5)

        vp = pts_zyx[valid_hw]
        margin = 68
        bz0 = max(0, int(np.floor(vp[:, 0].min())) - margin)
        by0 = max(0, int(np.floor(vp[:, 1].min())) - margin)
        bx0 = max(0, int(np.floor(vp[:, 2].min())) - margin)
        bz1 = int(np.ceil(vp[:, 0].max())) + margin
        by1 = int(np.ceil(vp[:, 1].max())) + margin
        bx1 = int(np.ceil(vp[:, 2].max())) + margin

        sub_cache = WORK / "data" / f"ct_{cid}.npy"
        if sub_cache.exists():
            ct_u8 = np.load(sub_cache)
            bz1, by1, bx1 = bz0 + ct_u8.shape[0], by0 + ct_u8.shape[1], bx0 + ct_u8.shape[2]
        else:
            if src["volume"] not in zarr_cache:
                zarr_cache[src["volume"]] = open_s3_zarr_level0(src["volume"])
            arr = zarr_cache[src["volume"]]
            bz1, by1, bx1 = min(bz1, arr.shape[0]), min(by1, arr.shape[1]), min(bx1, arr.shape[2])
            t0 = time.time()
            raw = None
            for attempt in range(4):
                try:
                    raw = np.asarray(arr[bz0:bz1, by0:by1, bx0:bx1])
                    break
                except Exception as e:
                    print(f"  [retry {attempt+1}/4] zarr slice {cid}: {e}", flush=True)
                    time.sleep(2.0 * (attempt + 1))
            if raw is None:
                raise RuntimeError(f"Failed zarr slice for {cid}")
            if raw.dtype == np.uint8:
                ct_u8 = raw
            elif raw.dtype == np.uint16:
                ct_u8 = (raw >> 8).astype(np.uint8)
            else:
                ct_u8 = np.clip(raw * 255.0, 0, 255).astype(np.uint8)
            np.save(sub_cache, ct_u8)
            sup_frac = float(train_mask.mean())
            pos_sup = float(y_sharp[train_mask].mean()) if train_mask.any() else 0.0
            print(
                f"  Fetched {cid:18s} ({src['scroll']:9s} {src['ref_type']:12s}) "
                f"shape={ct_u8.shape} sup={sup_frac:.2f} pos_sup={pos_sup:.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        pts_local = pts_zyx.copy()
        pts_local[..., 0] -= bz0
        pts_local[..., 1] -= by0
        pts_local[..., 2] -= bx0

        # Active supervised flat points for Stage 1 (strictly excludes masked gray halo!)
        pts_flat = pts_local[train_mask]
        tgt_flat = y_sharp[train_mask]
        w_flat = w_sharp[train_mask]
        pos_idx = np.flatnonzero(tgt_flat > 0.5)

        # 2D coordinates for Stage 2 contiguous patch sampling (with Sobel edge loss)
        rc_all = np.argwhere(train_mask)
        rc_pos = np.argwhere(train_mask & (y_sharp > 0.5))

        loaded[cid] = {
            "id": cid, "split": c["split"], "scroll": src["scroll"], "px_um": src["px_um"],
            "ref_type": src["ref_type"], "is_human": is_human,
            "ct_u8": ct_u8,
            "pts_local": pts_local, "valid_hw": valid_hw, "eval_mask": eval_mask,
            "train_mask": train_mask, "y_sharp": y_sharp, "w_sharp": w_sharp,
            "normals": normals_zyx, "ref_cont": ref_cont, "ref_bin": ref_bin,
            "pts_flat": pts_flat, "tgt_flat": tgt_flat, "w_flat": w_flat,
            "pos_idx": pos_idx, "rc_all": rc_all, "rc_pos": rc_pos,
        }
        np.save(WORK / "preds" / f"{cid}_ref.npy", ref_cont)

    seg_cache_rv.clear()
    seg_cache_av.clear()
    print(f"Loaded all {len(loaded)} crops cleanly (uint8 CT in RAM).", flush=True)
    return loaded


def sample_train_view_d0(crop: dict, rng: np.random.Generator, side: int = 128, upsample: float = 2.0, max_pts: int = 4096):
    """Stage 1 sampler: strict d=0 points from train_mask (masked gray halo excluded)."""
    ct_u8 = crop["ct_u8"]
    Dz, Dy, Dx = ct_u8.shape
    pts_all = crop["pts_flat"]
    tgt_all = crop["tgt_flat"]
    w_all = crop["w_flat"]
    if len(pts_all) == 0:
        return None

    raw_side = int(round(side / upsample))  # 64 for 2x
    if len(crop["pos_idx"]) > 0 and rng.random() < 0.40:
        center_i = int(rng.choice(crop["pos_idx"]))
    else:
        center_i = int(rng.integers(0, len(pts_all)))
    jitter = 20.0 / upsample
    cp = pts_all[center_i] + rng.uniform(-jitter, jitter, size=3)

    oz = int(np.floor(cp[0] - raw_side / 2.0))
    oy = int(np.floor(cp[1] - raw_side / 2.0))
    ox = int(np.floor(cp[2] - raw_side / 2.0))

    win = np.zeros((raw_side, raw_side, raw_side), dtype=np.float32)
    sz0, sy0, sx0 = max(0, oz), max(0, oy), max(0, ox)
    sz1, sy1, sx1 = min(Dz, oz + raw_side), min(Dy, oy + raw_side), min(Dx, ox + raw_side)
    if sz1 > sz0 and sy1 > sy0 and sx1 > sx0:
        win[sz0 - oz : sz1 - oz, sy0 - oy : sy1 - oy, sx0 - ox : sx1 - ox] = ct_u8[sz0:sz1, sy0:sy1, sx0:sx1].astype(np.float32) / 255.0
    val = win > 0.005

    rel = (pts_all - np.array([oz, oy, ox], dtype=np.float32)) * upsample
    inside = (
        (rel[:, 0] >= 4.0) & (rel[:, 0] <= side - 5.0) &
        (rel[:, 1] >= 4.0) & (rel[:, 1] <= side - 5.0) &
        (rel[:, 2] >= 4.0) & (rel[:, 2] <= side - 5.0)
    )
    idx = np.flatnonzero(inside)
    if len(idx) < 32:
        return None
    if len(idx) > max_pts:
        idx = rng.choice(idx, size=max_pts, replace=False)

    pts = rel[idx].copy()
    tgt = tgt_all[idx].copy()
    wt = w_all[idx].copy()

    for ax in range(3):
        if rng.random() < 0.5:
            win = np.flip(win, axis=ax)
            val = np.flip(val, axis=ax)
            pts[:, ax] = (side - 1.0) - pts[:, ax]
    if rng.random() < 0.5:
        win = np.swapaxes(win, 1, 2)
        val = np.swapaxes(val, 1, 2)
        pts = pts[:, [0, 2, 1]]

    return np.ascontiguousarray(win), np.ascontiguousarray(val), pts, tgt, wt


def sample_train_patch_2d(crop: dict, rng: np.random.Generator, side: int = 128, upsample: float = 2.0, patch_hw: int = 48):
    """
    Stage 2 sampler: extracts a contiguous 2D surface patch (patch_hw x patch_hw) centered inside
    the 3D window so we can compute exact 2D Sobel gradient / edge loss on d=0!
    """
    ct_u8 = crop["ct_u8"]
    Dz, Dy, Dx = ct_u8.shape
    H, W = crop["train_mask"].shape
    rc_all = crop["rc_all"]
    rc_pos = crop["rc_pos"]
    if len(rc_all) == 0:
        return None

    if len(rc_pos) > 0 and rng.random() < 0.45:
        rc = rc_pos[int(rng.integers(0, len(rc_pos)))]
    else:
        rc = rc_all[int(rng.integers(0, len(rc_all)))]
    r_c, c_c = int(rc[0]), int(rc[1])
    half = patch_hw // 2
    r0 = max(0, min(H - patch_hw, r_c - half))
    c0 = max(0, min(W - patch_hw, c_c - half))

    pts_2d = crop["pts_local"][r0 : r0 + patch_hw, c0 : c0 + patch_hw]  # (ph, pw, 3)
    tmask_2d = crop["train_mask"][r0 : r0 + patch_hw, c0 : c0 + patch_hw]
    tgt_2d = crop["y_sharp"][r0 : r0 + patch_hw, c0 : c0 + patch_hw]
    if tmask_2d.sum() < 64:
        return None

    cp = crop["pts_local"][r_c, c_c] + rng.uniform(-5.0, 5.0, size=3)
    raw_side = int(round(side / upsample))  # 64
    oz = int(np.floor(cp[0] - raw_side / 2.0))
    oy = int(np.floor(cp[1] - raw_side / 2.0))
    ox = int(np.floor(cp[2] - raw_side / 2.0))

    win = np.zeros((raw_side, raw_side, raw_side), dtype=np.float32)
    sz0, sy0, sx0 = max(0, oz), max(0, oy), max(0, ox)
    sz1, sy1, sx1 = min(Dz, oz + raw_side), min(Dy, oy + raw_side), min(Dx, ox + raw_side)
    if sz1 > sz0 and sy1 > sy0 and sx1 > sx0:
        win[sz0 - oz : sz1 - oz, sy0 - oy : sy1 - oy, sx0 - ox : sx1 - ox] = ct_u8[sz0:sz1, sy0:sy1, sx0:sx1].astype(np.float32) / 255.0
    val = win > 0.005

    rel_2d = (pts_2d - np.array([oz, oy, ox], dtype=np.float32)) * upsample
    inside_2d = (
        tmask_2d &
        (rel_2d[..., 0] >= 4.0) & (rel_2d[..., 0] <= side - 5.0) &
        (rel_2d[..., 1] >= 4.0) & (rel_2d[..., 1] <= side - 5.0) &
        (rel_2d[..., 2] >= 4.0) & (rel_2d[..., 2] <= side - 5.0)
    )
    if inside_2d.sum() < 64:
        return None

    pts_out = rel_2d.copy()
    for ax in range(3):
        if rng.random() < 0.5:
            win = np.flip(win, axis=ax)
            val = np.flip(val, axis=ax)
            pts_out[..., ax] = (side - 1.0) - pts_out[..., ax]
    if rng.random() < 0.5:
        win = np.swapaxes(win, 1, 2)
        val = np.swapaxes(val, 1, 2)
        pts_out = pts_out[..., [0, 2, 1]]

    return (
        np.ascontiguousarray(win),
        np.ascontiguousarray(val),
        np.ascontiguousarray(pts_out),
        np.ascontiguousarray(tgt_2d.astype(np.float32)),
        np.ascontiguousarray(inside_2d),
    )


def augment_intensity_raw(ct_BDHW: torch.Tensor, val_BDHW: torch.Tensor) -> torch.Tensor:
    B = ct_BDHW.shape[0]
    device = ct_BDHW.device
    scale = torch.empty((B, 1, 1, 1), device=device).uniform_(0.88, 1.12)
    shift = torch.empty((B, 1, 1, 1), device=device).uniform_(-0.03, 0.03)
    gamma = torch.empty((B, 1, 1, 1), device=device).uniform_(0.88, 1.12)
    noise = torch.randn_like(ct_BDHW) * 0.010
    out = (ct_BDHW.clamp(1e-4, 1.0) ** gamma) * scale + shift + noise
    return torch.where(val_BDHW, out.clamp(0.0, 1.0), 0.0)


def bce_dice_sharp(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, dice_w: float = 0.5) -> torch.Tensor:
    """Natural calibration BCE (pos_weight=1.0) + dice_w * SoftDice on masked d=0 targets."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    l_bce = (bce * weights).sum() / weights.sum().clamp(min=1e-6)
    probs = torch.sigmoid(logits)
    inter = (probs * targets * weights).sum()
    denom = ((probs + targets) * weights).sum()
    l_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return l_bce + dice_w * l_dice


def sobel_edge_loss_2d(probs_hw: torch.Tensor, target_hw: torch.Tensor, valid_hw: torch.Tensor, sobel_x: torch.Tensor, sobel_y: torch.Tensor) -> torch.Tensor:
    """2D Sobel gradient L1 loss on d=0 surface, strictly masked to 3x3 valid neighborhoods."""
    p = probs_hw[None, None]
    t = target_hw[None, None]
    v = valid_hw[None, None].float()
    v3 = (F.avg_pool2d(v, kernel_size=3, stride=1) > 0.999).float()
    if v3.sum() < 16.0:
        return torch.zeros((), device=probs_hw.device, dtype=probs_hw.dtype)
    gx_p = F.conv2d(p, sobel_x)
    gy_p = F.conv2d(p, sobel_y)
    gx_t = F.conv2d(t, sobel_x)
    gy_t = F.conv2d(t, sobel_y)
    diff = (gx_p - gx_t).abs() + (gy_p - gy_t).abs()
    return (diff * v3).sum() / v3.sum().clamp(min=1.0)


def anchor_l2_loss(model: torch.nn.Module, pretrained_params: list[torch.Tensor], anchor_lambda: float) -> torch.Tensor:
    acc = torch.zeros((), device=pretrained_params[0].device, dtype=torch.float32)
    for p, p0 in zip(model.parameters(), pretrained_params):
        acc = acc + (p.float() - p0).pow(2).sum()
    return anchor_lambda * acc


def infer_crop(
    model,
    crop: dict,
    *,
    upsample_factor: float = 2.0,
    step: int = 64,
    batch_size: int = 12,
    tta_flips: bool = False,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int]:
    side = model.config.view_side
    stride = model.config.field_stride
    reach = float(side - stride)

    ct_gpu = torch.from_numpy(crop["ct_u8"]).to(device=device, dtype=torch.float32) / 255.0
    val_gpu = ct_gpu > 0.005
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
    rel_c = cell_p3 - cell_min
    keys_p = (rel_c[:, 0] * span[1] + rel_c[:, 1]) * span[2] + rel_c[:, 2]
    order = np.argsort(keys_p, kind="mergesort")
    keys_sorted = keys_p[order]
    pts_sorted = pts_p3[order]
    nrm_sorted = nrm_p3[order]

    win_set: set[tuple[int, int, int]] = set()
    for p_c, p_r in zip(cell_p3, rem_p3):
        b = [min(max_back, int((reach - p_r[a]) // step)) for a in range(3)]
        for dz in range(b[0] + 1):
            for dy in range(b[1] + 1):
                for dx in range(b[2] + 1):
                    win_set.add((int(p_c[0] - dz), int(p_c[1] - dy), int(p_c[2] - dx)))
    windows = sorted(win_set)

    d_offsets = [-1.0, 0.0, 1.0]
    totals = {d: np.zeros(P, dtype=np.float64) for d in d_offsets}
    weights = {d: np.zeros(P, dtype=np.float64) for d in d_offsets}
    sigma = side / 4.0
    half = (side - 1) / 2.0
    raw_side = int(round(side / upsample_factor))

    tta_modes = [(), (1,), (2,), (1, 2)] if tta_flips else [()]

    model.eval()
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch_w = windows[i : i + batch_size]
            B = len(batch_w)
            origins = np.array(batch_w, dtype=np.int64) * step

            ct_raw = torch.zeros((B, raw_side, raw_side, raw_side), dtype=torch.float32, device=device)
            val_raw = torch.zeros((B, raw_side, raw_side, raw_side), dtype=torch.bool, device=device)
            for k in range(B):
                oz = int(round(origins[k, 0] / upsample_factor))
                oy = int(round(origins[k, 1] / upsample_factor))
                ox = int(round(origins[k, 2] / upsample_factor))
                sz0, sy0, sx0 = max(0, oz), max(0, oy), max(0, ox)
                sz1, sy1, sx1 = min(Dz, oz + raw_side), min(Dy, oy + raw_side), min(Dx, ox + raw_side)
                if sz1 > sz0 and sy1 > sy0 and sx1 > sx0:
                    ct_raw[k, sz0 - oz : sz1 - oz, sy0 - oy : sy1 - oy, sx0 - ox : sx1 - ox] = ct_gpu[sz0:sz1, sy0:sy1, sx0:sx1]
                    val_raw[k, sz0 - oz : sz1 - oz, sy0 - oy : sy1 - oy, sx0 - ox : sx1 - ox] = val_gpu[sz0:sz1, sy0:sy1, sx0:sx1]

            if upsample_factor != 1.0:
                ct_BDHW = F.interpolate(ct_raw[:, None], size=(side, side, side), mode="trilinear", align_corners=False)[:, 0]
                val_BDHW = F.interpolate(val_raw[:, None].float(), size=(side, side, side), mode="nearest")[:, 0] > 0.5
            else:
                ct_BDHW, val_BDHW = ct_raw, val_raw

            sp_B = torch.ones((B,), dtype=torch.float64, device=device)
            field_acc = None
            for flips in tta_modes:
                c_in = torch.flip(ct_BDHW, dims=flips) if flips else ct_BDHW
                v_in = torch.flip(val_BDHW, dims=flips) if flips else val_BDHW
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    f_out = model(c_in, v_in, sp_B).float()
                if flips:
                    f_dims = tuple(a + 1 for a in flips)
                    f_out = torch.flip(f_out, dims=f_dims)
                field_acc = f_out if field_acc is None else (field_acc + f_out)
            field_BCDHW = field_acc / float(len(tta_modes))

            rel_w = np.array(batch_w, dtype=np.int64) - cell_min
            n_back = max_back + 1
            offs = np.arange(n_back, dtype=np.int64)
            oz_g, oy_g = np.meshgrid(offs, offs, indexing="ij")
            oz_g = oz_g.ravel()
            oy_g = oy_g.ravel()
            z_idx = rel_w[:, None, 0] + oz_g[None, :]
            y_idx = rel_w[:, None, 1] + oy_g[None, :]
            x0 = np.clip(rel_w[:, None, 2], 0, span[2] - 1)
            x1 = np.clip(rel_w[:, None, 2] + max_back, 0, span[2] - 1)
            ok = (z_idx >= 0) & (z_idx < span[0]) & (y_idx >= 0) & (y_idx < span[1])
            z_c = np.clip(z_idx, 0, span[0] - 1)
            y_c = np.clip(y_idx, 0, span[1] - 1)
            lo_k = (z_c * span[1] + y_c) * span[2] + x0
            hi_k = (z_c * span[1] + y_c) * span[2] + x1
            left = np.searchsorted(keys_sorted, lo_k, side="left")
            right = np.where(ok, np.searchsorted(keys_sorted, hi_k, side="right"), left)

            for k in range(B):
                slices = [np.arange(a, b, dtype=np.int64) for a, b in zip(left[k], right[k]) if b > a]
                if not slices:
                    continue
                pos_Q = np.concatenate(slices)
                orig_3 = origins[k].astype(np.float64)
                for d in d_offsets:
                    vox_np = (pts_sorted[pos_Q] + d * nrm_sorted[pos_Q]) - orig_3
                    inside = ((vox_np >= 0.0) & (vox_np <= reach)).all(axis=1)
                    if not inside.any():
                        continue
                    pos_I = pos_Q[inside]
                    v_np_I = vox_np[inside].astype(np.float32)
                    v_I = torch.from_numpy(v_np_I).to(device)
                    near = torch.floor(v_I + 0.5).long().clamp(0, side - 1)
                    seen = val_BDHW[k, near[:, 0], near[:, 1], near[:, 2]]
                    if not seen.any():
                        continue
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
    for th in np.quantile(y_score, np.linspace(0.45, 0.99, 55)):
        pb = y_score >= th
        tp = float((pb & (y_true == 1)).sum())
        fp = float((pb & (y_true == 0)).sum())
        fn = float(((~pb) & (y_true == 1)).sum())
        f1 = (2 * tp) / max(2 * tp + fp + fn, 1.0)
        iou = tp / max(tp + fp + fn, 1.0)
        if f1 > best_f1:
            best_f1, best_iou, best_th = f1, iou, float(th)
    p10, p50, p90, p95 = np.percentile(y_score, [10, 50, 90, 95])
    res = {
        "n_eval": int(len(y_true)),
        "pos_rate": round(float(y_true.mean()), 4),
        "roc_auc": round(auc, 4),
        "ap": round(ap, 4),
        "best_dice": round(best_f1, 4),
        "best_iou": round(best_iou, 4),
        "best_th": round(best_th, 4),
        "pred_mean": round(float(y_score.mean()), 4),
        "pred_p10": round(float(p10), 4),
        "pred_p50": round(float(p50), 4),
        "pred_p90": round(float(p90), 4),
        "pred_p95": round(float(p95), 4),
    }
    if crop["ref_type"] in ("reader_v3", "consensus_2t"):
        yc = crop["ref_cont"][m].astype(np.float64)
        res["pearson_r"] = round(float(pearsonr(yc, y_score)[0]), 4)
        res["spearman_rho"] = round(float(spearmanr(yc, y_score)[0]), 4)
    return res


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float):
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.mul_(decay).add_(p, alpha=1.0 - decay)


def evaluate_val_set(model, val_gp: list[dict], val_hu: list[dict], upsample: float, device: torch.device) -> dict:
    gp_aucs, gp_aps, gp_p50s = [], [], []
    hu_aucs, hu_aps, hu_p50s = [], [], []
    for c in val_gp:
        p0, _, _ = infer_crop(model, c, upsample_factor=upsample, device=device)
        m = compute_metrics(p0, c)
        gp_aucs.append(m["roc_auc"]); gp_aps.append(m["ap"]); gp_p50s.append(m["pred_p50"])
    for c in val_hu:
        p0, _, _ = infer_crop(model, c, upsample_factor=upsample, device=device)
        m = compute_metrics(p0, c)
        hu_aucs.append(m["roc_auc"]); hu_aps.append(m["ap"]); hu_p50s.append(m["pred_p50"])
    gp_score = 0.5 * float(np.mean(gp_aucs)) + 0.5 * float(np.mean(gp_aps))
    hu_score = 0.5 * float(np.mean(hu_aucs)) + 0.5 * float(np.mean(hu_aps))
    sel_score = 0.5 * gp_score + 0.5 * hu_score
    return {
        "val_gp_auc": round(float(np.mean(gp_aucs)), 4),
        "val_gp_ap": round(float(np.mean(gp_aps)), 4),
        "val_gp_p50": round(float(np.mean(gp_p50s)), 4),
        "val_hu_auc": round(float(np.mean(hu_aucs)), 4),
        "val_hu_ap": round(float(np.mean(hu_aps)), 4),
        "val_hu_p50": round(float(np.mean(hu_p50s)), 4),
        "sel_score": round(sel_score, 4),
    }


def train_stage1(
    variant_name: str,
    crops: dict[str, dict],
    pretrained_params: list[torch.Tensor],
    *,
    upsample: float = 2.0,
    steps: int = 1800,
    batch_size: int = 4,
    lr_head: float = 6e-5,
    lr_enc: float = 1.5e-5,
    anchor_lambda: float = 1e-4,
    dice_w: float = 0.5,
    val_every: int = 300,
    seed: int = 42,
    device: torch.device,
) -> tuple[dict, torch.nn.Module]:
    print(f"\n================ PHASE 4 STAGE 1: {variant_name} (steps={steps}, lr_enc={lr_enc}, lr_head={lr_head}, anchor={anchor_lambda}) ================", flush=True)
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

    # weight_decay=0.0 because we explicitly anchor toward pre-trained stos weights!
    param_groups = [
        {"params": list(model.encoder.parameters()) + list(model.attention.parameters()), "lr": lr_enc},
        {"params": list(model.decoder.parameters()) + list(model.ink.parameters()), "lr": lr_head},
    ]
    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
    warmup = max(80, steps // 15)

    def lr_lambda(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / float(warmup)
        prog = float(step_i - warmup) / float(max(1, steps - warmup))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # 50% human labels + 50% masked high-conf GP consensus (25% 1447 + 25% 0841)
    train_groups = {
        "PHerc1447": [c for c in crops.values() if c["split"] == "train" and c["scroll"] == "PHerc1447"],
        "PHerc0841": [c for c in crops.values() if c["split"] == "train" and c["scroll"] == "PHerc0841"],
        "PHerc0139": [c for c in crops.values() if c["split"] == "train" and c["scroll"] == "PHerc0139"],
    }
    group_names = ["PHerc1447", "PHerc0841", "PHerc0139"]
    group_probs = [0.25, 0.25, 0.50]

    val_gp = [c for c in crops.values() if c["split"] == "val" and not c["is_human"]]
    val_hu = [c for c in crops.values() if c["split"] == "val" and c["is_human"]]

    history = []
    best_val_score = -1.0
    best_step = 0
    best_state = None
    running_loss = 0.0
    running_anchor = 0.0
    loss_cnt = 0

    for step in range(1, steps + 1):
        model.train()
        wins, vals, pts_list, tgt_list, wt_list = [], [], [], [], []
        attempts = 0
        while len(wins) < batch_size and attempts < batch_size * 12:
            attempts += 1
            g = group_names[int(rng.choice(len(group_names), p=group_probs))]
            crop = train_groups[g][int(rng.integers(0, len(train_groups[g])))]
            samp = sample_train_view_d0(crop, rng, side=side, upsample=upsample, max_pts=4096)
            if samp is None:
                continue
            w, v, p, t, wt = samp
            wins.append(w); vals.append(v); pts_list.append(p); tgt_list.append(t); wt_list.append(wt)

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
            p0c = torch.from_numpy(pts_list[k]).to(device).clamp(0.0, reach)
            tg = torch.from_numpy(tgt_list[k]).to(device)
            wt = torch.from_numpy(wt_list[k]).to(device)
            f0 = stos_model.sample_field(field_f[k], p0c, stride)
            l0 = stos_model.ink_logits(model.ink, f0)
            losses.append(bce_dice_sharp(l0, tg, wt, dice_w=dice_w))

        l_sup = torch.stack(losses).mean()
        l_anc = anchor_l2_loss(model, pretrained_params, anchor_lambda)
        loss = l_sup + l_anc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema_model, model, decay=min(0.995, (step + 1.0) / (step + 10.0)))

        running_loss += float(l_sup.item())
        running_anchor += float(l_anc.item())
        loss_cnt += 1

        if step % val_every == 0 or step == steps:
            avg_loss = running_loss / max(loss_cnt, 1)
            avg_anc = running_anchor / max(loss_cnt, 1)
            running_loss = 0.0
            running_anchor = 0.0
            loss_cnt = 0

            vrec = evaluate_val_set(ema_model, val_gp, val_hu, upsample, device)
            rec = {
                "step": step,
                "train_loss": round(avg_loss, 4),
                "anchor_loss": round(avg_anc, 5),
                **vrec,
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            mark = ""
            if vrec["sel_score"] > best_val_score:
                best_val_score = vrec["sel_score"]
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            print(
                f"  [{variant_name}] step={step:4d}/{steps} loss={avg_loss:.4f} anc={avg_anc:.4f} "
                f"val_0800(AUC={vrec['val_gp_auc']:.4f},AP={vrec['val_gp_ap']:.4f},p50={vrec['val_gp_p50']:.3f}) "
                f"val_w035(AUC={vrec['val_hu_auc']:.4f},AP={vrec['val_hu_ap']:.4f},p50={vrec['val_hu_p50']:.3f}) "
                f"sel={vrec['sel_score']:.4f} ({rec['elapsed_s']}s){mark}",
                flush=True,
            )

    assert best_state is not None
    ema_model.load_state_dict(best_state)
    ema_model.to(device).eval()

    ckpt_out = WORK / "checkpoints" / f"best_stos_9um_{variant_name}.pt"
    raw_orig = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    torch.save({
        "settings": raw_orig["settings"],
        "teacher": best_state,
        "phase4_meta": {
            "stage": 1, "variant": variant_name, "upsample": upsample,
            "steps": steps, "best_step": best_step, "best_val_score": round(best_val_score, 4),
            "pos_weight": 1.0, "strict_d0": True, "anchor_lambda": anchor_lambda,
            "train_mix": "50% PHerc0139 (human) + 25% PHerc1447 (masked GP) + 25% PHerc0841 (masked GP)",
        },
    }, ckpt_out)
    print(f"  Saved {ckpt_out.name} (best_step={best_step}, best_val_score={best_val_score:.4f})", flush=True)

    return {
        "variant": variant_name, "stage": 1, "upsample": upsample,
        "steps": steps, "best_step": best_step, "best_val_score": round(best_val_score, 4),
        "train_elapsed_s": round(time.time() - t0, 1), "history": history,
    }, ema_model


def train_stage2_sharpen(
    variant_name: str,
    stage1_model: torch.nn.Module,
    crops: dict[str, dict],
    pretrained_params: list[torch.Tensor],
    *,
    upsample: float = 2.0,
    steps: int = 700,
    batch_size: int = 4,
    lr_head: float = 1.8e-5,
    lr_enc: float = 4.5e-6,
    anchor_lambda: float = 1e-4,
    dice_w: float = 0.5,
    edge_w: float = 0.25,
    patch_hw: int = 48,
    val_every: int = 175,
    seed: int = 43,
    device: torch.device,
) -> tuple[dict, torch.nn.Module]:
    print(f"\n================ PHASE 4 STAGE 2: {variant_name} (steps={steps}, lr_enc={lr_enc}, lr_head={lr_head}, edge_w={edge_w}) ================", flush=True)
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = copy.deepcopy(stage1_model).to(device)
    for p in model.parameters():
        p.requires_grad = True
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad = False

    side = model.config.view_side
    stride = model.config.field_stride
    reach = float(side - stride)

    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device, dtype=torch.float32).view(1, 1, 3, 3) / 4.0
    sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=device, dtype=torch.float32).view(1, 1, 3, 3) / 4.0

    param_groups = [
        {"params": list(model.encoder.parameters()) + list(model.attention.parameters()), "lr": lr_enc},
        {"params": list(model.decoder.parameters()) + list(model.ink.parameters()), "lr": lr_head},
    ]
    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
    warmup = max(40, steps // 12)

    def lr_lambda(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / float(warmup)
        prog = float(step_i - warmup) / float(max(1, steps - warmup))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # 80% human binary labels + 20% masked high-conf GP consensus (10% 1447 + 10% 0841)
    train_groups = {
        "PHerc1447": [c for c in crops.values() if c["split"] == "train" and c["scroll"] == "PHerc1447"],
        "PHerc0841": [c for c in crops.values() if c["split"] == "train" and c["scroll"] == "PHerc0841"],
        "PHerc0139": [c for c in crops.values() if c["split"] == "train" and c["scroll"] == "PHerc0139"],
    }
    group_names = ["PHerc1447", "PHerc0841", "PHerc0139"]
    group_probs = [0.10, 0.10, 0.80]

    val_gp = [c for c in crops.values() if c["split"] == "val" and not c["is_human"]]
    val_hu = [c for c in crops.values() if c["split"] == "val" and c["is_human"]]

    # Evaluate starting point (step 0 = Stage 1 best) so Stage 2 never regresses on val
    v0 = evaluate_val_set(ema_model, val_gp, val_hu, upsample, device)
    best_val_score = v0["sel_score"]
    best_step = 0
    best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
    history = [{"step": 0, "train_loss": 0.0, "edge_loss": 0.0, "anchor_loss": 0.0, **v0, "elapsed_s": 0.0}]
    print(
        f"  [{variant_name}] step=   0/{steps} (Stage1 init) "
        f"val_0800(AUC={v0['val_gp_auc']:.4f},AP={v0['val_gp_ap']:.4f},p50={v0['val_gp_p50']:.3f}) "
        f"val_w035(AUC={v0['val_hu_auc']:.4f},AP={v0['val_hu_ap']:.4f},p50={v0['val_hu_p50']:.3f}) "
        f"sel={v0['sel_score']:.4f}",
        flush=True,
    )

    running_loss = 0.0
    running_edge = 0.0
    running_anc = 0.0
    loss_cnt = 0

    for step in range(1, steps + 1):
        model.train()
        wins, vals, pts2d_list, tgt2d_list, mask2d_list = [], [], [], [], []
        attempts = 0
        while len(wins) < batch_size and attempts < batch_size * 15:
            attempts += 1
            g = group_names[int(rng.choice(len(group_names), p=group_probs))]
            crop = train_groups[g][int(rng.integers(0, len(train_groups[g])))]
            samp = sample_train_patch_2d(crop, rng, side=side, upsample=upsample, patch_hw=patch_hw)
            if samp is None:
                continue
            w, v, p2d, t2d, m2d = samp
            wins.append(w); vals.append(v); pts2d_list.append(p2d); tgt2d_list.append(t2d); mask2d_list.append(m2d)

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
        sup_losses = []
        edge_losses = []
        for k in range(len(wins)):
            p2d = torch.from_numpy(pts2d_list[k]).to(device).clamp(0.0, reach)  # (ph, pw, 3)
            t2d = torch.from_numpy(tgt2d_list[k]).to(device)                    # (ph, pw)
            m2d = torch.from_numpy(mask2d_list[k]).to(device)                   # (ph, pw) bool

            ph, pw = t2d.shape
            p_flat = p2d.reshape(-1, 3)
            f0 = stos_model.sample_field(field_f[k], p_flat, stride)
            l_flat = stos_model.ink_logits(model.ink, f0)
            l2d = l_flat.view(ph, pw)

            m_f = m2d.float()
            sup_losses.append(bce_dice_sharp(l2d.reshape(-1), t2d.reshape(-1), m_f.reshape(-1), dice_w=dice_w))
            edge_losses.append(sobel_edge_loss_2d(torch.sigmoid(l2d), t2d, m2d, sobel_x, sobel_y))

        l_sup = torch.stack(sup_losses).mean()
        l_edge = torch.stack(edge_losses).mean()
        l_anc = anchor_l2_loss(model, pretrained_params, anchor_lambda)
        loss = l_sup + edge_w * l_edge + l_anc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema_model, model, decay=min(0.99, (step + 1.0) / (step + 10.0)))

        running_loss += float(l_sup.item())
        running_edge += float(l_edge.item())
        running_anc += float(l_anc.item())
        loss_cnt += 1

        if step % val_every == 0 or step == steps:
            avg_loss = running_loss / max(loss_cnt, 1)
            avg_edge = running_edge / max(loss_cnt, 1)
            avg_anc = running_anc / max(loss_cnt, 1)
            running_loss = 0.0
            running_edge = 0.0
            running_anc = 0.0
            loss_cnt = 0

            vrec = evaluate_val_set(ema_model, val_gp, val_hu, upsample, device)
            rec = {
                "step": step,
                "train_loss": round(avg_loss, 4),
                "edge_loss": round(avg_edge, 4),
                "anchor_loss": round(avg_anc, 5),
                **vrec,
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            mark = ""
            if vrec["sel_score"] > best_val_score:
                best_val_score = vrec["sel_score"]
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                mark = " *BEST*"
            print(
                f"  [{variant_name}] step={step:4d}/{steps} loss={avg_loss:.4f} edge={avg_edge:.4f} anc={avg_anc:.4f} "
                f"val_0800(AUC={vrec['val_gp_auc']:.4f},AP={vrec['val_gp_ap']:.4f},p50={vrec['val_gp_p50']:.3f}) "
                f"val_w035(AUC={vrec['val_hu_auc']:.4f},AP={vrec['val_hu_ap']:.4f},p50={vrec['val_hu_p50']:.3f}) "
                f"sel={vrec['sel_score']:.4f} ({rec['elapsed_s']}s){mark}",
                flush=True,
            )

    # Always save the Stage 2 final-or-best checkpoint; also save step-700 if best_step == 0 so we can inspect both
    ema_model.load_state_dict(best_state)
    ema_model.to(device).eval()

    ckpt_out = WORK / "checkpoints" / f"best_stos_9um_{variant_name}.pt"
    raw_orig = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    torch.save({
        "settings": raw_orig["settings"],
        "teacher": best_state,
        "phase4_meta": {
            "stage": 2, "variant": variant_name, "upsample": upsample,
            "steps": steps, "best_step": best_step, "best_val_score": round(best_val_score, 4),
            "pos_weight": 1.0, "strict_d0": True, "edge_w": edge_w, "anchor_lambda": anchor_lambda,
            "train_mix": "80% PHerc0139 (human) + 10% PHerc1447 (masked GP) + 10% PHerc0841 (masked GP)",
        },
    }, ckpt_out)
    print(f"  Saved {ckpt_out.name} (best_step={best_step}, best_val_score={best_val_score:.4f})", flush=True)

    return {
        "variant": variant_name, "stage": 2, "upsample": upsample,
        "steps": steps, "best_step": best_step, "best_val_score": round(best_val_score, 4),
        "train_elapsed_s": round(time.time() - t0, 1), "history": history,
    }, ema_model


def plot_before_after_01(
    cid: str,
    crop: dict,
    zs2: np.ndarray,
    s1: np.ndarray,
    s2_tta: np.ndarray,
    m_zs2: dict,
    m_s1: dict,
    m_s2: dict,
    out_png: Path,
):
    """Strict [0, 1] probability scale comparison so background cleanliness is 100% honest."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), dpi=150)
    ref = crop["ref_cont"]
    if crop["is_human"]:
        ref_vis = np.where(crop["eval_mask"], ref, np.nan)
        ref_title = f"Human Ink Labels\n({cid})"
    else:
        ref_vis = ref
        ref_title = f"Reference (reader-v3)\n({cid})"

    panels = [
        (ref_vis, ref_title, "gray"),
        (zs2,    f"Zero-Shot stos 2x [0,1]\nAUC={m_zs2['roc_auc']:.3f} AP={m_zs2['ap']:.3f} Dice={m_zs2['best_dice']:.3f} p50={m_zs2['pred_p50']:.3f}", "inferno"),
        (s1,     f"Phase 4 Stage 1 [0,1]\nAUC={m_s1['roc_auc']:.3f} AP={m_s1['ap']:.3f} Dice={m_s1['best_dice']:.3f} p50={m_s1['pred_p50']:.3f}", "inferno"),
        (s2_tta, f"Phase 4 Stage 2 + TTA [0,1]\nAUC={m_s2['roc_auc']:.3f} AP={m_s2['ap']:.3f} Dice={m_s2['best_dice']:.3f} p50={m_s2['pred_p50']:.3f}", "inferno"),
    ]
    for ax, (arr, title, cmap) in zip(axes, panels):
        ax.imshow(arr, cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_curves_p4(stages_info: dict, out_png: Path):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.0), dpi=140)
    for name, info in stages_info.items():
        h = [x for x in info["history"] if x["step"] > 0]
        st = [x["step"] for x in h]
        axes[0].plot(st, [x["train_loss"] for x in h], marker="o", label=name)
        axes[1].plot(st, [x["val_gp_auc"] for x in h], marker="o", label=name)
        axes[2].plot(st, [x["val_hu_auc"] for x in h], marker="o", label=name)
        axes[3].plot(st, [x["val_hu_p50"] for x in h], marker="o", label=name)
    axes[0].set_title("Train Loss (BCE+0.5*Dice)"); axes[0].set_xlabel("Step"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_title("Val AUC (PHerc0800)"); axes[1].set_xlabel("Step"); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    axes[2].set_title("Val AUC (PHerc0139 w035)"); axes[2].set_xlabel("Step"); axes[2].grid(alpha=0.3); axes[2].legend(fontsize=8)
    axes[3].set_title("Val Median Prob p50 (w035)"); axes[3].set_xlabel("Step"); axes[3].grid(alpha=0.3); axes[3].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main():
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    crops_spec = json.load(open(WORK / "crops_p3.json"))["crops"]
    crops = prepare_all_crops(crops_spec)

    eval_ids = [c["id"] for c in crops_spec if c["split"] in ("val", "test")]
    test_ids = [c["id"] for c in crops_spec if c["split"] == "test"]

    results = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "n_train": sum(1 for c in crops.values() if c["split"] == "train"),
        "n_val": sum(1 for c in crops.values() if c["split"] == "val"),
        "n_test": sum(1 for c in crops.values() if c["split"] == "test"),
        "stages": {},
        "eval_d0": {},
        "eval_nmax": {},
    }

    # 1. Zero-shot 2x baseline + cache frozen pre-trained stos parameters for L2 anchor
    print("\n=== Evaluating Zero-Shot 2x Baseline ===", flush=True)
    zs_model, _ = stos_model.load_checkpoint(CKPT_PATH, weights="teacher", device=device)
    zs_model.eval()
    pretrained_params = [p.detach().float().clone().to(device) for p in zs_model.parameters()]

    zs2_preds = {}
    results["eval_d0"]["zeroshot_2x"] = {}
    results["eval_nmax"]["zeroshot_2x"] = {}
    for cid in eval_ids:
        p_d0, p_nm, _ = infer_crop(zs_model, crops[cid], upsample_factor=2.0, device=device)
        zs2_preds[cid] = p_d0
        m0 = compute_metrics(p_d0, crops[cid])
        mn = compute_metrics(p_nm, crops[cid])
        results["eval_d0"]["zeroshot_2x"][cid] = m0
        results["eval_nmax"]["zeroshot_2x"][cid] = mn
        np.save(WORK / "preds" / f"{cid}_zeroshot_2x_d0.npy", p_d0)
        print(
            f"  [zeroshot_2x             ] {cid:18s} AUC={m0['roc_auc']:.4f} AP={m0['ap']:.4f} "
            f"Dice={m0['best_dice']:.4f} p10={m0['pred_p10']:.3f} p50={m0['pred_p50']:.3f} p90={m0['pred_p90']:.3f}",
            flush=True,
        )
    del zs_model
    torch.cuda.empty_cache()

    # 2. Stage 1: p4_stage1_sharp_hybrid (1800 steps)
    s1_name = "p4_stage1_sharp_hybrid"
    s1_info, s1_model = train_stage1(
        s1_name, crops, pretrained_params,
        upsample=2.0, steps=1800, batch_size=4,
        lr_head=6e-5, lr_enc=1.5e-5, anchor_lambda=1e-4, dice_w=0.5,
        val_every=300, seed=42, device=device,
    )
    results["stages"][s1_name] = s1_info

    # Evaluate Stage 1 (no TTA and 4-flip TTA)
    s1_preds = {}
    for tag, tta in [(s1_name, False), (f"{s1_name}_tta4", True)]:
        results["eval_d0"][tag] = {}
        results["eval_nmax"][tag] = {}
        for cid in eval_ids:
            p_d0, p_nm, _ = infer_crop(s1_model, crops[cid], upsample_factor=2.0, tta_flips=tta, device=device)
            if not tta:
                s1_preds[cid] = p_d0
            m0 = compute_metrics(p_d0, crops[cid])
            mn = compute_metrics(p_nm, crops[cid])
            results["eval_d0"][tag][cid] = m0
            results["eval_nmax"][tag][cid] = mn
            np.save(WORK / "preds" / f"{cid}_{tag}_d0.npy", p_d0)
            print(
                f"  [{tag:24s}] {cid:18s} AUC={m0['roc_auc']:.4f} AP={m0['ap']:.4f} "
                f"Dice={m0['best_dice']:.4f} p10={m0['pred_p10']:.3f} p50={m0['pred_p50']:.3f} p90={m0['pred_p90']:.3f}",
                flush=True,
            )

    # 3. Stage 2: p4_stage2_human_sharpen (700 steps from Stage 1 best)
    s2_name = "p4_stage2_human_sharpen"
    s2_info, s2_model = train_stage2_sharpen(
        s2_name, s1_model, crops, pretrained_params,
        upsample=2.0, steps=700, batch_size=4,
        lr_head=1.8e-5, lr_enc=4.5e-6, anchor_lambda=1e-4, dice_w=0.5, edge_w=0.25,
        patch_hw=48, val_every=175, seed=43, device=device,
    )
    results["stages"][s2_name] = s2_info

    # Evaluate Stage 2 (no TTA and 4-flip TTA)
    s2_tta_preds = {}
    for tag, tta in [(s2_name, False), (f"{s2_name}_tta4", True)]:
        results["eval_d0"][tag] = {}
        results["eval_nmax"][tag] = {}
        for cid in eval_ids:
            p_d0, p_nm, _ = infer_crop(s2_model, crops[cid], upsample_factor=2.0, tta_flips=tta, device=device)
            if tta:
                s2_tta_preds[cid] = p_d0
            m0 = compute_metrics(p_d0, crops[cid])
            mn = compute_metrics(p_nm, crops[cid])
            results["eval_d0"][tag][cid] = m0
            results["eval_nmax"][tag][cid] = mn
            np.save(WORK / "preds" / f"{cid}_{tag}_d0.npy", p_d0)
            print(
                f"  [{tag:24s}] {cid:18s} AUC={m0['roc_auc']:.4f} AP={m0['ap']:.4f} "
                f"Dice={m0['best_dice']:.4f} p10={m0['pred_p10']:.3f} p50={m0['pred_p50']:.3f} p90={m0['pred_p90']:.3f}",
                flush=True,
            )

    # 4. Generate honest [0, 1] comparison PNGs + training curves
    plot_curves_p4(results["stages"], WORK / "figures" / "training_curves_p4.png")
    for cid in test_ids + ["va_0139_w035_0", "va_0800_s1_0"]:
        if cid not in crops:
            continue
        plot_before_after_01(
            cid, crops[cid],
            zs2_preds[cid],
            s1_preds[cid],
            s2_tta_preds[cid],
            results["eval_d0"]["zeroshot_2x"][cid],
            results["eval_d0"][s1_name][cid],
            results["eval_d0"][f"{s2_name}_tta4"][cid],
            out_png=WORK / "figures" / f"before_after_01_{cid}.png",
        )

    results["total_elapsed_s"] = round(time.time() - t_all, 1)
    with open(WORK / "metrics_p4.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL DONE in {results['total_elapsed_s']}s! Wrote metrics_p4.json.", flush=True)


if __name__ == "__main__":
    main()
