#!/usr/bin/env python3
"""
Phase 3: Hybrid 2-Teacher Consensus (reader-v3 + argus-v3) + Real Human Labels
3D Ink Distillation into stos-25.57m-linear-fs4 at ~9 um (2x trilinear -> ~4.5 um).

Key upgrades from Phase 2:
  1. 32 diverse training crops (up from 10):
       - 20 crops from PHerc1447 (3 wraps) & PHerc0841 (3 segments) with 2-teacher
         geometric-mean consensus targets (calibrated reader-v3 + argus-v3).
       - 12 crops from PHerc0139 (w040, w041, w044) with REAL binary human ink labels.
  2. True cross-scroll / cross-wrap validation (5 crops):
       - 3 crops from PHerc0800 (100% unseen scroll in training!)
       - 2 crops from PHerc0139 w035 (100% unseen wrap with real human labels!)
  3. Exact same 3 strict held-out test crops as Phase 1 & Phase 2:
       - PHerc0211 cropA (r0=400, c0=3900) — unseen Grand Prize scroll
       - PHerc0211 cropB (r0=1024, c0=4096) — unseen Grand Prize scroll
       - PHerc0139 w039  (r0=4300, c0=2400) — unseen wrap, real human labels
  4. Two focused variants at 2x (~4.5 um):
       - p3_2x_hybrid_bce        (weighted BCE, 60% consensus / 40% human)
       - p3_2x_hybrid_focal_dice (Focal-BCE gamma=1.5 + 0.20 Soft-Dice, 60% consensus / 40% human)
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
WORK = Path(os.environ.get("WORK_DIR", "./work_p3"))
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
        "av3": "PHerc0800/segments/20251028220955-auto_grown_20251028220955262/ink-detection/PHerc0800-20251028220955-8.64um-1.2m-116keV-volume-20250521135224-20261117205746-argus-v3-tile384-stride192.tif",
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


def calibrate_consensus_2t(rv_u8: np.ndarray, av_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Calibrate reader-v3 (floor ~68, ink ~185) and argus-v3 (floor ~45, ink ~220)
    and combine via geometric mean sqrt(y_rv * y_av) + agreement confidence weights.
    """
    rv = rv_u8.astype(np.float32)
    av = av_u8.astype(np.float32)
    lo_r = max(72.0, float(np.percentile(rv[rv > 10], 35))) if (rv > 10).any() else 72.0
    lo_a = max(48.0, float(np.percentile(av[av > 10], 35))) if (av > 10).any() else 48.0
    y_r = np.clip((rv - lo_r) / max(185.0 - lo_r, 20.0), 0.0, 1.0)
    y_a = np.clip((av - lo_a) / max(220.0 - lo_a, 25.0), 0.0, 1.0)
    y_cons = np.sqrt(y_r * y_a).astype(np.float32)
    agree_bg = (y_r <= 0.12) & (y_a <= 0.12)
    agree_ink = (y_r >= 0.55) & (y_a >= 0.55)
    w_conf = np.where(agree_bg | agree_ink, 1.0, 0.20).astype(np.float32)
    return y_cons, w_conf


def prepare_all_crops(crops_list: list[dict]) -> dict[str, dict]:
    print(f"=== Preparing {len(crops_list)} crops (2-teacher consensus + real human labels) ===", flush=True)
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
            y_cal, w_conf = calibrate_consensus_2t(rv, av)
            ref_cont = y_cal.copy()
            ref_bin = (rv > 155) & (av > 155)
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
            ref_bin = rv > 160  # Exact Phase 1 & Phase 2 evaluation definition!
            y_cal = ref_cont.copy()
            w_conf = np.ones((sz, sz), dtype=np.float32)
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
            y_cal = ref_cont.copy()
            w_conf = np.where(sup_crop > 0, 1.4, 0.0).astype(np.float32)
            eval_mask_extra = sup_crop > 0
            is_human = True

        pts_zyx, valid_hw, normals_zyx = load_tifxyz_crop(tdir, r0, c0, sz)
        eval_mask = valid_hw & eval_mask_extra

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
            print(f"  Fetched {cid:18s} ({src['scroll']:9s} {src['ref_type']:12s}) shape={ct_u8.shape} pos={ref_bin[eval_mask].mean():.3f} ({time.time()-t0:.1f}s)", flush=True)

        pts_local = pts_zyx.copy()
        pts_local[..., 0] -= bz0
        pts_local[..., 1] -= by0
        pts_local[..., 2] -= bx0

        # Sample strictly from supervised & valid surface points
        pts_flat = pts_local[eval_mask]
        nrm_flat = normals_zyx[eval_mask]
        tgt_flat = y_cal[eval_mask]
        w_flat = w_conf[eval_mask]
        pos_idx = np.flatnonzero((tgt_flat > 0.60) & (w_flat > 0.5))

        loaded[cid] = {
            "id": cid, "split": c["split"], "scroll": src["scroll"], "px_um": src["px_um"],
            "ref_type": src["ref_type"], "is_human": is_human,
            "ct_u8": ct_u8,
            "pts_local": pts_local, "valid_hw": valid_hw, "eval_mask": eval_mask,
            "normals": normals_zyx, "ref_cont": ref_cont, "ref_bin": ref_bin,
            "pts_flat": pts_flat, "nrm_flat": nrm_flat, "tgt_flat": tgt_flat, "w_flat": w_flat,
            "pos_idx": pos_idx,
        }
        np.save(WORK / "preds" / f"{cid}_ref.npy", ref_cont)

    seg_cache_rv.clear()
    seg_cache_av.clear()
    print(f"Loaded all {len(loaded)} crops cleanly (uint8 CT in RAM).", flush=True)
    return loaded


def sample_train_view(crop: dict, rng: np.random.Generator, side: int = 128, upsample: float = 2.0, max_pts: int = 4096):
    ct_u8 = crop["ct_u8"]
    Dz, Dy, Dx = ct_u8.shape
    pts_all = crop["pts_flat"]
    nrm_all = crop["nrm_flat"]
    tgt_all = crop["tgt_flat"]
    w_all = crop["w_flat"]

    raw_side = int(round(side / upsample))  # 64 for 2x
    if len(crop["pos_idx"]) > 0 and rng.random() < 0.60:
        center_i = int(rng.choice(crop["pos_idx"]))
    else:
        center_i = int(rng.integers(0, len(pts_all)))
    jitter = 22.0 / upsample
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
    if len(idx) == 0:
        return None
    if len(idx) > max_pts:
        idx = rng.choice(idx, size=max_pts, replace=False)

    pts = rel[idx].copy()
    nrm = (nrm_all[idx] * upsample).copy()
    tgt = tgt_all[idx].copy()
    wt = w_all[idx].copy()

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


def weighted_bce(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, pos_weight: float = 1.8) -> torch.Tensor:
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    loss_q = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw, reduction="none")
    return (loss_q * weights).sum() / weights.sum().clamp(min=1e-6)


def focal_bce_dice(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, gamma: float = 1.5, pos_weight: float = 1.8, dice_w: float = 0.20) -> torch.Tensor:
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw, reduction="none")
    probs = torch.sigmoid(logits)
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)
    focal = ((1.0 - pt).clamp(min=1e-4) ** gamma) * bce
    l_focal = (focal * weights).sum() / weights.sum().clamp(min=1e-6)

    # Weighted soft Dice
    inter = (probs * targets * weights).sum()
    denom = ((probs + targets) * weights).sum()
    l_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return (1.0 - dice_w) * l_focal + dice_w * l_dice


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

            # Locate points in each window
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
    if crop["ref_type"] in ("reader_v3", "consensus_2t"):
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
    loss_type: str,
    upsample: float,
    steps: int,
    batch_size: int,
    lr_head: float,
    lr_enc: float,
    val_every: int,
    seed: int,
    device: torch.device,
) -> tuple[dict, torch.nn.Module]:
    print(f"\n================ TRAIN P3: {variant_name} (loss={loss_type}, upsample={upsample}x, steps={steps}) ================", flush=True)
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

    param_groups = [
        {"params": list(model.encoder.parameters()) + list(model.attention.parameters()), "lr": lr_enc},
        {"params": list(model.decoder.parameters()) + list(model.ink.parameters()), "lr": lr_head},
    ]
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    warmup = max(100, steps // 15)

    def lr_lambda(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / float(warmup)
        prog = float(step_i - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Balanced sampling: 30% PHerc1447 (consensus), 30% PHerc0841 (consensus), 40% PHerc0139 (human)
    train_groups = {
        "PHerc1447": [c for c in crops.values() if c["split"] == "train" and c["scroll"] == "PHerc1447"],
        "PHerc0841": [c for c in crops.values() if c["split"] == "train" and c["scroll"] == "PHerc0841"],
        "PHerc0139": [c for c in crops.values() if c["split"] == "train" and c["scroll"] == "PHerc0139"],
    }
    group_names = ["PHerc1447", "PHerc0841", "PHerc0139"]
    group_probs = [0.30, 0.30, 0.40]

    val_gp = [c for c in crops.values() if c["split"] == "val" and not c["is_human"]]
    val_hu = [c for c in crops.values() if c["split"] == "val" and c["is_human"]]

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
        while len(wins) < batch_size and attempts < batch_size * 10:
            attempts += 1
            g = group_names[int(rng.choice(len(group_names), p=group_probs))]
            crop = train_groups[g][int(rng.integers(0, len(train_groups[g])))]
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

            if loss_type == "bce":
                losses.append(0.65 * weighted_bce(l0, tg, wt) + 0.35 * weighted_bce(lmax, tg, wt))
            else:
                losses.append(0.65 * focal_bce_dice(l0, tg, wt) + 0.35 * focal_bce_dice(lmax, tg, wt))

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

            gp_aucs, gp_aps = [], []
            for vc in val_gp:
                p_d0, _, _ = infer_crop(ema_model, vc, upsample_factor=upsample, device=device)
                m0 = compute_metrics(p_d0, vc)
                gp_aucs.append(m0["roc_auc"]); gp_aps.append(m0["ap"])

            hu_aucs, hu_aps = [], []
            for vc in val_hu:
                p_d0, _, _ = infer_crop(ema_model, vc, upsample_factor=upsample, device=device)
                m0 = compute_metrics(p_d0, vc)
                hu_aucs.append(m0["roc_auc"]); hu_aps.append(m0["ap"])

            gp_score = 0.5 * float(np.mean(gp_aucs)) + 0.5 * float(np.mean(gp_aps))
            hu_score = 0.5 * float(np.mean(hu_aucs)) + 0.5 * float(np.mean(hu_aps))
            sel_score = 0.5 * gp_score + 0.5 * hu_score

            rec = {
                "step": step,
                "train_loss": round(avg_loss, 4),
                "val_gp_auc": round(float(np.mean(gp_aucs)), 4),
                "val_gp_ap": round(float(np.mean(gp_aps)), 4),
                "val_hu_auc": round(float(np.mean(hu_aucs)), 4),
                "val_hu_ap": round(float(np.mean(hu_aps)), 4),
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
            print(
                f"  [{variant_name}] step={step:4d}/{steps} loss={avg_loss:.4f} "
                f"val_0800(AUC={rec['val_gp_auc']:.4f},AP={rec['val_gp_ap']:.4f}) "
                f"val_0139w035(AUC={rec['val_hu_auc']:.4f},AP={rec['val_hu_ap']:.4f}) "
                f"sel={sel_score:.4f} ({rec['elapsed_s']}s){mark}",
                flush=True,
            )

    assert best_state is not None
    ema_model.load_state_dict(best_state)
    ema_model.to(device).eval()

    ckpt_out = WORK / "checkpoints" / f"best_stos_9um_{variant_name}.pt"
    raw_orig = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    save_obj = {
        "settings": raw_orig["settings"],
        "teacher": best_state,
        "phase3_meta": {
            "variant": variant_name, "loss_type": loss_type, "upsample": upsample,
            "steps": steps, "best_step": best_step, "best_val_score": round(best_val_score, 4),
            "train_mix": "30% PHerc1447 (2t) + 30% PHerc0841 (2t) + 40% PHerc0139 (human)",
            "val_set": "PHerc0800 (3 crops, unseen scroll) + PHerc0139 w035 (2 crops, unseen wrap human)",
        },
    }
    torch.save(save_obj, ckpt_out)
    print(f"  Saved {ckpt_out.name} (best_step={best_step}, best_val_score={best_val_score:.4f})", flush=True)

    return {
        "variant": variant_name,
        "loss_type": loss_type,
        "upsample": upsample,
        "steps": steps,
        "best_step": best_step,
        "best_val_score": round(best_val_score, 4),
        "train_elapsed_s": round(time.time() - t0, 1),
        "history": history,
    }, ema_model


def plot_before_after(cid: str, crop: dict, zs1: np.ndarray, zs2: np.ndarray, p3: np.ndarray, m_zs1: dict, m_zs2: dict, m_p3: dict, best_label: str, out_png: Path):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), dpi=150)
    ref = crop["ref_cont"]
    if crop["is_human"]:
        ref_vis = np.where(crop["eval_mask"], ref, np.nan)
        ref_title = f"Human Ink Labels\n({cid})"
    else:
        ref_vis = ref
        ref_title = f"Reference (reader-v3)\n({cid})"

    panels = [
        (ref_vis, ref_title, "gray", (0.0, 1.0)),
        (zs1, f"Zero-Shot stos 1x\nAUC={m_zs1['roc_auc']:.3f} AP={m_zs1['ap']:.3f} Dice={m_zs1['best_dice']:.3f}", "inferno", None),
        (zs2, f"Zero-Shot stos 2x\nAUC={m_zs2['roc_auc']:.3f} AP={m_zs2['ap']:.3f} Dice={m_zs2['best_dice']:.3f}", "inferno", None),
        (p3,  f"Phase 3 {best_label}\nAUC={m_p3['roc_auc']:.3f} AP={m_p3['ap']:.3f} Dice={m_p3['best_dice']:.3f}", "inferno", None),
    ]
    for ax, (arr, title, cmap, vlim) in zip(axes, panels):
        if vlim is None:
            fin = arr[np.isfinite(arr)]
            lo, hi = (float(np.percentile(fin, 2)), float(np.percentile(fin, 99.5))) if len(fin) else (0.0, 1.0)
            if hi <= lo + 1e-4:
                lo, hi = 0.0, 1.0
        else:
            lo, hi = vlim
        ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_curves(variants_info: dict, out_png: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=140)
    for vname, info in variants_info.items():
        h = info["history"]
        st = [x["step"] for x in h]
        axes[0].plot(st, [x["train_loss"] for x in h], marker="o", label=vname)
        axes[1].plot(st, [x["val_gp_auc"] for x in h], marker="o", label=vname)
        axes[2].plot(st, [x["val_hu_auc"] for x in h], marker="o", label=vname)
    axes[0].set_title("Train Loss"); axes[0].set_xlabel("Step"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_title("Cross-Scroll Val AUC (PHerc0800)"); axes[1].set_xlabel("Step"); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    axes[2].set_title("Human-Label Val AUC (PHerc0139 w035)"); axes[2].set_xlabel("Step"); axes[2].grid(alpha=0.3); axes[2].legend(fontsize=8)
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
        "baselines": {},
        "variants": {},
        "eval_d0": {},
        "eval_nmax": {},
    }

    # 1. Zero-shot baselines (1x and 2x)
    print("\n=== Evaluating Zero-Shot Baselines (1x & 2x) ===", flush=True)
    zs_model, _ = stos_model.load_checkpoint(CKPT_PATH, weights="teacher", device=device)
    zs_model.eval()
    zs_preds = {"zeroshot_1x": {}, "zeroshot_2x": {}}
    for tag, up in [("zeroshot_1x", 1.0), ("zeroshot_2x", 2.0)]:
        results["eval_d0"][tag] = {}
        results["eval_nmax"][tag] = {}
        for cid in eval_ids:
            p_d0, p_nm, _ = infer_crop(zs_model, crops[cid], upsample_factor=up, device=device)
            zs_preds[tag][cid] = p_d0
            m0 = compute_metrics(p_d0, crops[cid])
            mn = compute_metrics(p_nm, crops[cid])
            results["eval_d0"][tag][cid] = m0
            results["eval_nmax"][tag][cid] = mn
            np.save(WORK / "preds" / f"{cid}_{tag}_d0.npy", p_d0)
            print(f"  [{tag:11s}] {cid:18s} AUC={m0['roc_auc']:.4f} AP={m0['ap']:.4f} Dice={m0['best_dice']:.4f}", flush=True)
    del zs_model
    torch.cuda.empty_cache()

    # 2. Train 2 focused hybrid variants at 2x (~4.5 um)
    configs = [
        ("p3_2x_hybrid_bce",        "bce",        2.0, 2800, 4, 8e-5, 1.2e-5, 350, 42),
        ("p3_2x_hybrid_focal_dice", "focal_dice", 2.0, 2800, 4, 8e-5, 1.2e-5, 350, 43),
    ]
    trained_models = {}
    var_preds = {}
    for vname, ltype, up, steps, bs, lrh, lre, vev, seed in configs:
        info, emodel = train_variant(
            vname, crops, loss_type=ltype, upsample=up, steps=steps,
            batch_size=bs, lr_head=lrh, lr_enc=lre, val_every=vev, seed=seed, device=device,
        )
        results["variants"][vname] = info
        results["eval_d0"][vname] = {}
        results["eval_nmax"][vname] = {}
        var_preds[vname] = {}
        print(f"\n--- Evaluating {vname} (best_step={info['best_step']}) ---", flush=True)
        for cid in eval_ids:
            p_d0, p_nm, _ = infer_crop(emodel, crops[cid], upsample_factor=up, device=device)
            var_preds[vname][cid] = p_d0
            m0 = compute_metrics(p_d0, crops[cid])
            mn = compute_metrics(p_nm, crops[cid])
            results["eval_d0"][vname][cid] = m0
            results["eval_nmax"][vname][cid] = mn
            np.save(WORK / "preds" / f"{cid}_{vname}_d0.npy", p_d0)
            np.save(WORK / "preds" / f"{cid}_{vname}_nmax.npy", p_nm)
            print(f"  [{vname:24s}] {cid:18s} AUC={m0['roc_auc']:.4f} AP={m0['ap']:.4f} Dice={m0['best_dice']:.4f}", flush=True)
        trained_models[vname] = emodel

    # 3. Pick winner strictly on validation score, run TTA-4 on winner + 50/50 ensemble
    best_vname = max(results["variants"].keys(), key=lambda k: results["variants"][k]["best_val_score"])
    results["best_variant_by_val"] = best_vname
    print(f"\n=== Best variant by cross-scroll+human val: {best_vname} (val_score={results['variants'][best_vname]['best_val_score']:.4f}) ===", flush=True)

    tta_tag = f"{best_vname}_tta4"
    results["eval_d0"][tta_tag] = {}
    results["eval_nmax"][tta_tag] = {}
    tta_preds = {}
    for cid in eval_ids:
        p_d0, p_nm, _ = infer_crop(trained_models[best_vname], crops[cid], upsample_factor=2.0, tta_flips=True, device=device)
        tta_preds[cid] = p_d0
        m0 = compute_metrics(p_d0, crops[cid])
        mn = compute_metrics(p_nm, crops[cid])
        results["eval_d0"][tta_tag][cid] = m0
        results["eval_nmax"][tta_tag][cid] = mn
        np.save(WORK / "preds" / f"{cid}_{tta_tag}_d0.npy", p_d0)
        print(f"  [{tta_tag:29s}] {cid:18s} AUC={m0['roc_auc']:.4f} AP={m0['ap']:.4f} Dice={m0['best_dice']:.4f}", flush=True)

    # Also evaluate TTA-4 50/50 ensemble of both Phase 3 variants (selected only if val_score beats single!)
    ens_tag = "p3_2x_hybrid_ens_tta4"
    results["eval_d0"][ens_tag] = {}
    other_vname = [k for k in trained_models if k != best_vname][0]
    ens_preds = {}
    for cid in eval_ids:
        p_other, _, _ = infer_crop(trained_models[other_vname], crops[cid], upsample_factor=2.0, tta_flips=True, device=device)
        p_ens = 0.5 * tta_preds[cid] + 0.5 * p_other
        ens_preds[cid] = p_ens
        m0 = compute_metrics(p_ens, crops[cid])
        results["eval_d0"][ens_tag][cid] = m0
        np.save(WORK / "preds" / f"{cid}_{ens_tag}_d0.npy", p_ens)
        print(f"  [{ens_tag:29s}] {cid:18s} AUC={m0['roc_auc']:.4f} AP={m0['ap']:.4f} Dice={m0['best_dice']:.4f}", flush=True)

    # 4. Generate comparison PNGs for all 3 held-out test crops + 1 val crop
    plot_curves(results["variants"], WORK / "figures" / "training_curves_p3.png")
    for cid in test_ids + ["va_0800_s1_0", "va_0139_w035_0"]:
        if cid not in crops:
            continue
        plot_before_after(
            cid, crops[cid],
            zs_preds["zeroshot_1x"][cid],
            zs_preds["zeroshot_2x"][cid],
            tta_preds[cid],
            results["eval_d0"]["zeroshot_1x"][cid],
            results["eval_d0"]["zeroshot_2x"][cid],
            results["eval_d0"][tta_tag][cid],
            best_label=f"{best_vname} + TTA",
            out_png=WORK / "figures" / f"before_after_{cid}.png",
        )

    results["total_elapsed_s"] = round(time.time() - t_all, 1)
    with open(WORK / "metrics_p3.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL DONE in {results['total_elapsed_s']}s! Wrote metrics_p3.json.", flush=True)


if __name__ == "__main__":
    main()
