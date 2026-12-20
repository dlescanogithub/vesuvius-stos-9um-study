#!/usr/bin/env python3
"""
Phase 1 Signal Test: 3D Ink Detection (stos) on 9 um Allowed Regions
Scrolls:
  1. PHerc0211 (Grand Prize, 9.362 um, vol 20250821151803, seg 20261028201525, z in [7890,8529] < 12944) -> ref: reader-v3
  2. PHerc1447 (Grand Prize, 8.640 um, vol 20250521151220, seg 20260928183143-w058, z in [13226,13817] < 16198) -> ref: reader-v3
  3. PHerc0139 (Non-GP, 9.362 um, vol 20250728140407, seg 20260302000000-w039, z in [4322,4956]) -> ref: human inklabels
"""
from __future__ import annotations

import json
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
WORK = Path(os.environ.get("WORK_DIR", "./work_p1"))
WORK.mkdir(parents=True, exist_ok=True)
(WORK / "preds").mkdir(exist_ok=True)
(WORK / "figures").mkdir(exist_ok=True)

# 1. Fetch official stos/model.py and checkpoint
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


def open_s3_zarr_level0(rel_path: str):
    url = f"{S3}/{rel_path.rstrip('/')}/0"
    store = fsspec.get_mapper(url)
    return zarr.open(store, mode="r")


def compute_ref_2p4um_cdf(n_quantiles: int = 1001) -> tuple[np.ndarray, dict]:
    """Sample valid CT voxels from 2 of stos's official 2.4 um training scrolls."""
    cache = WORK / "ref_2p4um_cdf.npz"
    if cache.exists():
        d = np.load(cache)
        return d["q_vals"], json.loads(str(d["meta"]))

    print("Sampling 2.4 um reference CDF from PHerc1667 & PHerc0139...", flush=True)
    ref_vols = [
        ("PHerc1667_2.399um", "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr"),
        ("PHerc0139_2.399um", "PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr"),
    ]
    samples = []
    stats = {}
    for name, rel in ref_vols:
        arr = open_s3_zarr_level0(rel)
        Z, Y, X = arr.shape
        cz, cy, cx = Z // 2, Y // 2, X // 2
        cube = np.asarray(arr[cz - 96 : cz + 96, cy - 96 : cy + 96, cx - 96 : cx + 96])
        if cube.dtype == np.uint8:
            f = cube.astype(np.float32) / 255.0
        elif cube.dtype == np.uint16:
            f = cube.astype(np.float32) / 65535.0
        else:
            f = cube.astype(np.float32)
        valid = f[f > 0.01]
        print(f"  {name}: shape={arr.shape}, dtype={cube.dtype}, valid_vox={len(valid)}, mean={valid.mean():.4f}, std={valid.std():.4f}", flush=True)
        stats[name] = {
            "shape": list(arr.shape), "dtype": str(cube.dtype), "n_valid": int(len(valid)),
            "mean": float(valid.mean()), "std": float(valid.std()),
            "p10": float(np.percentile(valid, 10)), "p50": float(np.percentile(valid, 50)), "p90": float(np.percentile(valid, 90)),
        }
        rng = np.random.default_rng(42)
        if len(valid) > 2_000_000:
            valid = rng.choice(valid, 2_000_000, replace=False)
        samples.append(valid)
    all_valid = np.concatenate(samples)
    qs = np.linspace(0.0, 1.0, n_quantiles)
    q_vals = np.quantile(all_valid, qs).astype(np.float32)
    meta = {"scrolls": stats, "combined_mean": float(all_valid.mean()), "combined_std": float(all_valid.std())}
    np.savez(cache, q_vals=q_vals, meta=json.dumps(meta))
    return q_vals, meta


def cdf_match(ct_float: np.ndarray, ref_q_vals: np.ndarray) -> np.ndarray:
    """CDF-match positive voxels of ct_float to ref_q_vals, preserving 0 background."""
    out = np.zeros_like(ct_float, dtype=np.float32)
    mask = ct_float > 0.01
    vals = ct_float[mask]
    if len(vals) == 0:
        return out
    qs = np.linspace(0.0, 1.0, len(ref_q_vals))
    src_q = np.quantile(vals, qs).astype(np.float32)
    out[mask] = np.interp(vals, src_q, ref_q_vals).astype(np.float32)
    return out


def load_tifxyz_crop(tifxyz_dir: Path, r0: int, c0: int, size: int = 512):
    """Bilinearly interpolate tifxyz (scale=0.05 -> 20px/cell) onto [r0:r0+size, c0:c0+size]."""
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


def infer_stos_on_surface(
    model,
    ct_gpu: torch.Tensor,
    valid_gpu: torch.Tensor,
    pts_local_zyx: np.ndarray,
    valid_hw: np.ndarray,
    normals_zyx: np.ndarray,
    *,
    upsample_factor: float = 1.0,
    spacing_val: float = 1.0,
    step: int = 64,
    batch_size: int = 12,
    tta_flips: bool = False,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Evaluate stos on surface points with on-the-fly GPU trilinear upsampling.
    Returns (prob_d0_HW, prob_nmax_HW, n_windows).
    """
    side = model.config.view_side
    stride = model.config.field_stride
    reach = float(side - stride)
    Dz, Dy, Dx = ct_gpu.shape
    H, W = valid_hw.shape

    pts_p3 = pts_local_zyx[valid_hw] * upsample_factor
    nrm_p3 = normals_zyx[valid_hw] * upsample_factor
    P = len(pts_p3)

    # Tile into windows of size side with step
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
    val_5d = valid_gpu[None, None]

    flip_configs = [()] if not tta_flips else [(), (1,), (2,), (3,)]

    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            bw = windows[i : i + batch_size]
            B = len(bw)
            origins = bw * step

            ct_list = []
            val_list = []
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

            sp_V = torch.full((B,), float(spacing_val), dtype=torch.float64, device=device)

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
    prob_nmax = np.nanmax(np.stack([probs[-1.0], probs[0.0], probs[1.0]], axis=0), axis=0)
    return prob_d0, prob_nmax, len(windows)


def compute_metrics(pred: np.ndarray, target_bin: np.ndarray, eval_mask: np.ndarray, target_cont: np.ndarray | None = None) -> dict:
    m = eval_mask & np.isfinite(pred)
    y_true = target_bin[m].astype(np.int32)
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
        "pos_rate": float(y_true.mean()),
        "roc_auc": round(auc, 4),
        "ap": round(ap, 4),
        "best_dice": round(best_f1, 4),
        "best_iou": round(best_iou, 4),
        "best_th": round(best_th, 4),
        "pred_mean": round(float(y_score.mean()), 4),
        "pred_p95": round(float(np.percentile(y_score, 95)), 4),
        "pred_max": round(float(y_score.max()), 4),
    }
    if target_cont is not None:
        yc = target_cont[m].astype(np.float64)
        res["pearson_r"] = round(float(pearsonr(yc, y_score)[0]), 4)
        res["spearman_rho"] = round(float(spearmanr(yc, y_score)[0]), 4)
    return res


def main():
    t_start = time.time()
    assert torch.cuda.is_available(), "CUDA not available on pod!"
    device = torch.device("cuda")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    model, ckpt_meta = stos_model.load_checkpoint(CKPT_PATH, weights="teacher", device=device)
    model.eval()
    print(f"Loaded stos: config={model.config}", flush=True)

    ref_q_vals, ref_meta = compute_ref_2p4um_cdf()

    scrolls = [
        {
            "name": "PHerc0211",
            "px_um": 9.362,
            "volume": "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr",
            "tifxyz": "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz",
            "ref_type": "reader_v3",
            "ref_path": "PHerc0211/segments/20261028201525-crop1711-lines123-v9/ink-detection/PHerc0211-20261028201525-9.362um-1.2m-113keV-volume-20250821151803-20261019111505-reader-v3-tile384-stride192.tif",
            "r0": 400, "c0": 3900, "size": 512,
        },
        {
            "name": "PHerc1447",
            "px_um": 8.640,
            "volume": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
            "tifxyz": "PHerc1447/segments/20260928183143-w058/mesh/20260928183143-on-20250521151220-8.64um.tifxyz",
            "ref_type": "reader_v3",
            "ref_path": "PHerc1447/segments/20260928183143-w058/ink-detection/PHerc1447-20260928183143-8.64um-1.2m-116keV-volume-20250521151220-20261019111505-reader-v3-tile384-stride192.tif",
            "r0": 3000, "c0": 2000, "size": 512,
        },
        {
            "name": "PHerc0139",
            "px_um": 9.362,
            "volume": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
            "tifxyz": "PHerc0139/segments/20260302000000-w039_2026030210/mesh/20260302000000-on-20250728140407-9.362um.tifxyz",
            "ref_type": "human_labels",
            "ref_path": None,
            "r0": 4300, "c0": 2400, "size": 512,
        },
    ]

    all_results = {"ref_2p4um_cdf": ref_meta, "scrolls": {}}

    for sc in scrolls:
        name = sc["name"]
        px_um = sc["px_um"]
        f_official = px_um / 2.399
        r0, c0, sz = sc["r0"], sc["c0"], sc["size"]
        print(f"\n================ {name} ({px_um} um, f_official={f_official:.3f}) ================", flush=True)

        tdir = WORK / "data" / name / "tifxyz"
        tdir.mkdir(parents=True, exist_ok=True)
        for fn in ["meta.json", "x.tif", "y.tif", "z.tif"]:
            p = tdir / fn
            if not p.exists():
                urllib.request.urlretrieve(f"{S3}/{sc['tifxyz']}/{fn}", p)

        pts_zyx, valid_hw, normals_zyx = load_tifxyz_crop(tdir, r0, c0, sz)

        if sc["ref_type"] == "reader_v3":
            rp = WORK / "data" / name / "reader_v3.tif"
            if not rp.exists():
                urllib.request.urlretrieve(f"{S3}/{sc['ref_path']}", rp)
            rv_full = np.array(Image.open(rp))
            ref_cont = rv_full[r0 : r0 + sz, c0 : c0 + sz].astype(np.float32) / 255.0
            ref_bin = rv_full[r0 : r0 + sz, c0 : c0 + sz] > 160
            eval_mask = valid_hw
        else:
            ink_crop = np.load(WORK / "data" / name / "ink_crop.npy")[:sz, :sz]
            sup_crop = np.load(WORK / "data" / name / "sup_crop.npy")[:sz, :sz]
            ref_bin = ink_crop > 0
            ref_cont = ref_bin.astype(np.float32)
            eval_mask = valid_hw & (sup_crop > 0)

        np.save(WORK / "preds" / f"{name}_ref.npy", ref_cont)

        vp = pts_zyx[valid_hw]
        margin = 48
        bz0 = max(0, int(np.floor(vp[:, 0].min())) - margin)
        by0 = max(0, int(np.floor(vp[:, 1].min())) - margin)
        bx0 = max(0, int(np.floor(vp[:, 2].min())) - margin)
        bz1 = int(np.ceil(vp[:, 0].max())) + margin
        by1 = int(np.ceil(vp[:, 1].max())) + margin
        bx1 = int(np.ceil(vp[:, 2].max())) + margin
        print(f"  Reading 9um CT subvolume z:[{bz0},{bz1}] y:[{by0},{by1}] x:[{bx0},{bx1}] -> shape=({bz1-bz0},{by1-by0},{bx1-bx0})", flush=True)
        t0 = time.time()
        arr = open_s3_zarr_level0(sc["volume"])
        bz1, by1, bx1 = min(bz1, arr.shape[0]), min(by1, arr.shape[1]), min(bx1, arr.shape[2])
        raw_sub = np.asarray(arr[bz0:bz1, by0:by1, bx0:bx1])
        print(f"  Downloaded CT subvolume in {time.time()-t0:.1f}s, dtype={raw_sub.dtype}, shape={raw_sub.shape}", flush=True)

        if raw_sub.dtype == np.uint8:
            ct_raw = raw_sub.astype(np.float32) / 255.0
        elif raw_sub.dtype == np.uint16:
            ct_raw = raw_sub.astype(np.float32) / 65535.0
        else:
            ct_raw = raw_sub.astype(np.float32)

        ct_cdf = cdf_match(ct_raw, ref_q_vals)
        valid_sub = (ct_raw > 0.01).astype(np.float32)

        ct_raw_gpu = torch.from_numpy(ct_raw).to(device)
        ct_cdf_gpu = torch.from_numpy(ct_cdf).to(device)
        val_gpu = torch.from_numpy(valid_sub).to(device)

        pts_local = pts_zyx - np.array([bz0, by0, bx0], dtype=np.float32)

        variants = [
            ("native_raw",        ct_raw_gpu, 1.0,        1.0,        False),
            ("native_film",       ct_raw_gpu, 1.0,        f_official, False),
            ("upsample_raw",      ct_raw_gpu, f_official, 1.0,        False),
            ("upsample_cdf",      ct_cdf_gpu, f_official, 1.0,        False),
            ("upsample_cdf_2.5x", ct_cdf_gpu, 2.5,        1.0,        False),
            ("upsample_cdf_tta",  ct_cdf_gpu, f_official, 1.0,        True),
        ]

        scroll_res = {
            "px_um": px_um,
            "f_official": round(f_official, 4),
            "bbox_zyx": [bz0, by0, bx0, bz1, by1, bx1],
            "ref_type": sc["ref_type"],
            "variants": {},
        }
        pred_maps = {}

        for vname, c_gpu, u_fac, sp_val, do_tta in variants:
            tv = time.time()
            p_d0, p_nmax, n_win = infer_stos_on_surface(
                model, c_gpu, val_gpu, pts_local, valid_hw, normals_zyx,
                upsample_factor=u_fac, spacing_val=sp_val,
                step=64, batch_size=12, tta_flips=do_tta, device=device,
            )
            dt = time.time() - tv
            m_d0 = compute_metrics(p_d0, ref_bin, eval_mask, ref_cont if sc["ref_type"] == "reader_v3" else None)
            m_nm = compute_metrics(p_nmax, ref_bin, eval_mask, ref_cont if sc["ref_type"] == "reader_v3" else None)
            scroll_res["variants"][vname] = {
                "upsample_factor": round(u_fac, 3),
                "spacing_val": round(sp_val, 3),
                "tta": do_tta,
                "n_windows": n_win,
                "runtime_s": round(dt, 1),
                "d0": m_d0,
                "normal_max_pm1": m_nm,
            }
            np.save(WORK / "preds" / f"{name}_{vname}_d0.npy", p_d0)
            np.save(WORK / "preds" / f"{name}_{vname}_nmax.npy", p_nmax)
            pred_maps[vname] = (p_d0, p_nmax)
            print(
                f"  [{vname:17s}] {dt:5.1f}s ({n_win:4d} win) | "
                f"d0: AUC={m_d0.get('roc_auc')} AP={m_d0.get('ap')} Dice={m_d0.get('best_dice')} r={m_d0.get('pearson_r','-')} | "
                f"nmax: AUC={m_nm.get('roc_auc')} AP={m_nm.get('ap')} Dice={m_nm.get('best_dice')}",
                flush=True,
            )

        all_results["scrolls"][name] = scroll_res

        fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=140)
        axes = axes.ravel()
        ref_title = "Reference: reader-v3 (2.5D)" if sc["ref_type"] == "reader_v3" else "Reference: Human Ink Labels"
        axes[0].imshow(ref_cont, cmap="gray", vmin=0.35 if sc["ref_type"]=="reader_v3" else 0.0, vmax=0.95 if sc["ref_type"]=="reader_v3" else 1.0)
        axes[0].set_title(f"{name} ({px_um} um)\n{ref_title}", fontsize=9)
        axes[0].axis("off")

        for idx, (vname, _, _, _, _) in enumerate(variants):
            ax = axes[idx + 1]
            pm = pred_maps[vname][0]
            m = scroll_res["variants"][vname]["d0"]
            vmax = max(0.25, float(np.nanpercentile(pm, 99.5))) if np.isfinite(pm).any() else 1.0
            ax.imshow(np.nan_to_num(pm, nan=0.0), cmap="inferno", vmin=0.0, vmax=vmax)
            ax.set_title(f"{vname}\nAUC={m.get('roc_auc')} AP={m.get('ap')} Dice={m.get('best_dice')}", fontsize=9)
            ax.axis("off")

        best_v = max(variants, key=lambda v: scroll_res["variants"][v[0]]["normal_max_pm1"].get("roc_auc", 0.0))[0]
        pm_nm = pred_maps[best_v][1]
        m_nm = scroll_res["variants"][best_v]["normal_max_pm1"]
        vmax = max(0.25, float(np.nanpercentile(pm_nm, 99.5))) if np.isfinite(pm_nm).any() else 1.0
        axes[7].imshow(np.nan_to_num(pm_nm, nan=0.0), cmap="inferno", vmin=0.0, vmax=vmax)
        axes[7].set_title(f"{best_v} (normal ±1 max)\nAUC={m_nm.get('roc_auc')} AP={m_nm.get('ap')} Dice={m_nm.get('best_dice')}", fontsize=9)
        axes[7].axis("off")

        plt.tight_layout()
        plt.savefig(WORK / "figures" / f"comparison_{name}.png")
        plt.close(fig)

        del ct_raw_gpu, ct_cdf_gpu, val_gpu
        torch.cuda.empty_cache()

    all_results["total_runtime_s"] = round(time.time() - t_start, 1)
    with open(WORK / "metrics.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDONE in {all_results['total_runtime_s']}s! Saved {WORK / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
