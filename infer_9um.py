#!/usr/bin/env python3
"""9 um ink inference with the fine-tuned 3D stos model (Phase 4 Stage 2) or the original public stos.

Given a ~9 um CT volume (local .npy/.zarr or a public open-data zarr URL) and a tifxyz surface
(local folder or URL), the script
  1. reads the surface points of a rectangular crop of the segment (same geometry as the study),
  2. cuts the CT sub-volume around that surface (+68 native voxels of margin),
  3. runs 128^3 sliding windows (step 64) with 2x trilinear upsampling inside each window,
     Gaussian blending with sigma = side/4, optional 4-view flip TTA,
  4. writes the ink probability on the surface at the segment's native resolution (.npy, .tif, .png).

The numerical path (window placement, upsampling, blending, TTA, normalisation) is copied from
scripts/train_distill_9um_p4.py::infer_crop, so outputs match the Phase 4 study.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"

# ---------------------------------------------------------------------------------------------
# Fine-tuned weights: GitHub Release asset, checked against WEIGHTS_SHA256 after download.
WEIGHTS_URL = "https://github.com/dlescanogithub/vesuvius-stos-9um-study/releases/download/v0.2.0/stos_9um_p4_stage2_inference.pt"
WEIGHTS_SHA256 = "13ed91193161648d4d3b1060a7d09ea262eb55ff72b02892acb996a8b5118cdd"
WEIGHTS_FILE = "stos_9um_p4_stage2_inference.pt"
ORIGINAL_STOS_URL = "https://huggingface.co/scrollprize/stos/resolve/main/stos-25.57m-linear-fs4.pt"
ORIGINAL_STOS_SHA256 = "6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba"
ORIGINAL_STOS_FILE = "stos-25.57m-linear-fs4.pt"
STOS_MODEL_URL = "https://raw.githubusercontent.com/ScrollPrize/villa/main/vesuvius/src/vesuvius/ink_detection/stos/model.py"
STOS_MODEL_SHA256 = "d9c1266311f870cc3655f632b2aad81e49d253b60cba4fe96f7d57662268bf37"

MARGIN = 68  # native voxels of CT kept around the surface, as in the study


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def is_url(s: str) -> bool:
    return str(s).startswith(("http://", "https://"))


def download(url: str, dst: Path, retries: int = 4) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for i in range(retries):
        try:
            tmp = dst.with_suffix(dst.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)
            return dst
        except Exception as e:  # network hiccups
            last = e
            time.sleep(2.0 * (i + 1))
    raise RuntimeError(f"download failed: {url}: {last}")


def cache_dir() -> Path:
    d = Path(os.environ.get("STOS9UM_CACHE", Path.home() / ".cache" / "stos9um"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch_checked(url: str, name: str, sha: str) -> Path:
    p = cache_dir() / name
    if p.exists() and sha256_file(p) == sha:
        return p
    log(f"Downloading {name} ...")
    download(url, p)
    got = sha256_file(p)
    if got != sha:
        p.unlink()
        raise RuntimeError(f"sha256 mismatch for {name}: expected {sha}, got {got}")
    return p


def resolve_weights(args) -> tuple[Path, str]:
    if args.original_stos:
        if args.weights:
            p, sha = Path(args.weights), ORIGINAL_STOS_SHA256
        else:
            return fetch_checked(ORIGINAL_STOS_URL, ORIGINAL_STOS_FILE, ORIGINAL_STOS_SHA256), "original_stos_2x"
        label = "original_stos_2x"
    else:
        sha, label = WEIGHTS_SHA256, "finetuned_p4_stage2"
        if args.weights:
            p = Path(args.weights)
        else:
            url = args.weights_url or WEIGHTS_URL
            if not is_url(url):
                raise SystemExit(
                    "No weights given and no valid download URL. "
                    "Pass --weights <file> with the downloaded stos_9um_p4_stage2_inference.pt "
                    f"(sha256 {WEIGHTS_SHA256})."
                )
            return fetch_checked(url, WEIGHTS_FILE, WEIGHTS_SHA256), label
    if not p.exists():
        raise SystemExit(f"weights file not found: {p}")
    if not args.no_sha_check:
        got = sha256_file(p)
        if got != sha:
            raise SystemExit(f"sha256 mismatch for {p}: expected {sha}, got {got} (use --no-sha-check to override)")
    return p, label


def import_stos_model():
    try:
        import stos_model  # vendored next to this script
        return stos_model
    except ImportError:
        pass
    p = cache_dir() / "stos_model.py"
    if not (p.exists() and sha256_file(p) == STOS_MODEL_SHA256):
        download(STOS_MODEL_URL, p)
        if sha256_file(p) != STOS_MODEL_SHA256:
            raise RuntimeError("downloaded stos model.py does not match the pinned sha256")
    sys.path.insert(0, str(p.parent))
    import stos_model
    return stos_model


def load_model(path: Path, device):
    import torch
    sm = import_stos_model()
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "settings" not in ck or "teacher" not in ck:
        raise SystemExit("checkpoint must contain 'settings' and 'teacher' (stos format)")
    model = sm.stos(sm.config_from_settings(ck["settings"]))
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["teacher"].items()}, strict=True)
    return model.to(device).eval(), sm


# ---------------------------------------------------------------------------------------------------------------------
# Surface geometry (same as the study: tifxyz sampled at pixel centres, scaled by meta.json "scale")
# ---------------------------------------------------------------------------------------------------------------------
def get_tifxyz_dir(src: str, workdir: Path) -> Path:
    if not is_url(src):
        p = Path(src)
        if not (p / "x.tif").exists():
            raise SystemExit(f"{p} is not a tifxyz folder (needs meta.json, x.tif, y.tif, z.tif)")
        return p
    d = workdir / ("tifxyz_" + hashlib.sha1(src.encode()).hexdigest()[:10])
    d.mkdir(parents=True, exist_ok=True)
    for fn in ["meta.json", "x.tif", "y.tif", "z.tif"]:
        if not (d / fn).exists():
            download(src.rstrip("/") + "/" + fn, d / fn)
    return d


def load_tifxyz(tifxyz_dir: Path, r0: int, c0: int, rows: int, cols: int):
    import tifffile
    from scipy.ndimage import map_coordinates

    meta_p = tifxyz_dir / "meta.json"
    meta = json.load(open(meta_p)) if meta_p.exists() else {}
    scale = meta.get("scale", [0.05, 0.05])
    sy, sx = float(scale[0]), float(scale[1])
    x_g = tifffile.imread(tifxyz_dir / "x.tif").astype(np.float64)
    y_g = tifffile.imread(tifxyz_dir / "y.tif").astype(np.float64)
    z_g = tifffile.imread(tifxyz_dir / "z.tif").astype(np.float64)
    gh, gw = x_g.shape
    full_rows, full_cols = int(round(gh / sy)), int(round(gw / sx))
    if rows <= 0:
        rows = full_rows - r0
    if cols <= 0:
        cols = full_cols - c0
    if r0 < 0 or c0 < 0 or r0 + rows > full_rows or c0 + cols > full_cols:
        raise SystemExit(f"crop r0={r0} c0={c0} rows={rows} cols={cols} is outside the segment ({full_rows}x{full_cols})")
    valid_g = ((x_g > 0) & (y_g > 0) & (z_g > 0) & np.isfinite(x_g) & np.isfinite(y_g) & np.isfinite(z_g)).astype(np.float64)
    rr = (np.arange(r0, r0 + rows, dtype=np.float64) + 0.5) * sy - 0.5
    cc = (np.arange(c0, c0 + cols, dtype=np.float64) + 0.5) * sx - 0.5
    RR, CC = np.meshgrid(rr, cc, indexing="ij")
    coords = np.stack([RR, CC], axis=0)
    x_hw = map_coordinates(x_g, coords, order=1, mode="nearest")
    y_hw = map_coordinates(y_g, coords, order=1, mode="nearest")
    z_hw = map_coordinates(z_g, coords, order=1, mode="nearest")
    v_hw = map_coordinates(valid_g, coords, order=1, mode="constant", cval=0.0) > 0.999
    pts = np.stack([z_hw, y_hw, x_hw], axis=-1).astype(np.float32)
    n = np.cross(np.gradient(pts, axis=0), np.gradient(pts, axis=1))
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n_unit = np.where(norm > 1e-6, n / np.maximum(norm, 1e-6), 0.0).astype(np.float32)
    return pts, v_hw, n_unit


# ---------------------------------------------------------------------------------------------------------------------
# CT volume
# ---------------------------------------------------------------------------------------------------------------------
def open_volume(src: str):
    """Return an indexable zyx array: zarr (local dir or URL, OME group -> level --level) or local .npy."""
    if src.endswith(".npy"):
        if is_url(src):
            raise SystemExit("a .npy volume must be a local file (download it first); URLs are supported for zarr only")
        return np.load(src, mmap_mode="r")
    import zarr

    if is_url(src):
        import fsspec
        base = src.rstrip("/")
        store = fsspec.get_mapper(base)
    else:
        base = src.rstrip("/")
        store = base
    arr = zarr.open(store, mode="r")
    return arr


def pick_level(arr, level: str):
    import zarr
    if isinstance(arr, zarr.Group):
        try:
            return arr[level]
        except KeyError:
            try:
                keys = sorted(arr.group_keys()) + sorted(arr.array_keys())
            except Exception:
                keys = "?"
            raise SystemExit(f"zarr group has no level '{level}' (members: {keys})")
    return arr


def read_subvolume(vol, z0, y0, x0, z1, y1, x1) -> np.ndarray:
    raw = None
    last = None
    for i in range(4):
        try:
            raw = np.asarray(vol[z0:z1, y0:y1, x0:x1])
            break
        except Exception as e:
            last = e
            log(f"  [retry {i+1}/4] reading CT: {e}")
            time.sleep(2.0 * (i + 1))
    if raw is None:
        raise RuntimeError(f"failed to read CT: {last}")
    if raw.dtype == np.uint8:
        return raw
    if raw.dtype == np.uint16:
        return (raw >> 8).astype(np.uint8)
    return np.clip(raw * 255.0, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------------
# Inference: copied from scripts/train_distill_9um_p4.py::infer_crop (Phase 4 protocol)
# ---------------------------------------------------------------------------------------------------------------------
def infer_surface(model, sm, ct_u8, pts_local, normals, valid_hw, *, upsample_factor=2.0, step=64,
                  batch_size=4, tta_flips=False, device=None, progress=True):
    import torch
    from torch.nn import functional as F

    side = model.config.view_side
    stride = model.config.field_stride
    reach = float(side - stride)

    ct_gpu = torch.from_numpy(np.array(ct_u8, dtype=np.uint8, order="C")).to(device=device, dtype=torch.float32) / 255.0  # writable copy (mmap .npy is read-only)
    val_gpu = ct_gpu > 0.005
    Dz, Dy, Dx = ct_gpu.shape
    H, W = valid_hw.shape

    pts_p3 = pts_local[valid_hw] * upsample_factor
    nrm_p3 = normals[valid_hw] * upsample_factor
    P = len(pts_p3)
    if P == 0:
        raise SystemExit("no valid surface points in this crop")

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

    d_offsets = [0.0]  # surface d=0 only (the study's reported metric)
    totals = {d: np.zeros(P, dtype=np.float64) for d in d_offsets}
    weights = {d: np.zeros(P, dtype=np.float64) for d in d_offsets}
    sigma = side / 4.0
    half = (side - 1) / 2.0
    raw_side = int(round(side / upsample_factor))
    tta_modes = [(), (1,), (2,), (1, 2)] if tta_flips else [()]
    use_amp = device.type == "cuda"

    t0 = time.time()
    model.eval()
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch_w = windows[i: i + batch_size]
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
                    ct_raw[k, sz0 - oz: sz1 - oz, sy0 - oy: sy1 - oy, sx0 - ox: sx1 - ox] = ct_gpu[sz0:sz1, sy0:sy1, sx0:sx1]
                    val_raw[k, sz0 - oz: sz1 - oz, sy0 - oy: sy1 - oy, sx0 - ox: sx1 - ox] = val_gpu[sz0:sz1, sy0:sy1, sx0:sx1]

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
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        f_out = model(c_in, v_in, sp_B).float()
                else:
                    f_out = model(c_in, v_in, sp_B).float()
                if flips:
                    f_out = torch.flip(f_out, dims=tuple(a + 1 for a in flips))
                field_acc = f_out if field_acc is None else (field_acc + f_out)
            field_BCDHW = field_acc / float(len(tta_modes))

            rel_w = np.array(batch_w, dtype=np.int64) - cell_min
            offs = np.arange(max_back + 1, dtype=np.int64)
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
                    feat_SC = sm.sample_field(field_BCDHW[k], v_I[seen], stride)
                    logit_S = sm.ink_logits(model.ink, feat_SC).cpu().numpy().astype(np.float64)
                    gauss_S = np.exp(-((v_np_I[seen_np].astype(np.float64) - half) ** 2) / (2.0 * sigma ** 2)).prod(axis=-1)
                    totals[d][idx_S] += gauss_S * logit_S
                    weights[d][idx_S] += gauss_S
            if progress:
                done = min(i + batch_size, len(windows))
                el = time.time() - t0
                log(f"  windows {done}/{len(windows)}  {el:.0f}s elapsed, ~{el / done * (len(windows) - done):.0f}s left")

    p_hw = np.full((H, W), np.nan, dtype=np.float32)
    seen_p = weights[0.0] > 0
    out_p = np.full(P, np.nan, dtype=np.float32)
    out_p[seen_p] = (1.0 / (1.0 + np.exp(-np.clip(totals[0.0][seen_p] / weights[0.0][seen_p], -40.0, 40.0)))).astype(np.float32)
    p_hw[valid_hw] = out_p
    return p_hw, len(windows)


def save_outputs(prob: np.ndarray, out: Path, png_scale: str = "percentile"):
    import tifffile
    from PIL import Image

    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out) + ".npy", prob.astype(np.float32))
    tifffile.imwrite(str(out) + ".tif", prob.astype(np.float32))
    finite = np.isfinite(prob)
    img = np.zeros(prob.shape, dtype=np.uint8)
    if finite.any():
        v = prob[finite]
        if png_scale == "percentile":
            lo, hi = np.percentile(v, [1, 99])
        else:
            lo, hi = 0.0, 1.0
        img[finite] = (np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    Image.fromarray(img).save(str(out) + ".png")
    return [str(out) + s for s in (".npy", ".tif", ".png")]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volume", required=True, help="9 um CT: local .zarr folder, local .npy (zyx), or open-data zarr URL")
    ap.add_argument("--volume-origin", type=int, nargs=3, default=[0, 0, 0], metavar=("Z", "Y", "X"),
                    help="for a cropped local volume (.npy or .zarr): zyx voxel in the full scan where the file starts "
                         "(default 0 0 0 = the file is the full scan, as for the public zarr)")
    ap.add_argument("--level", default="0", help="OME-Zarr pyramid level to read (default 0 = full resolution)")
    ap.add_argument("--tifxyz", required=True, help="tifxyz surface folder (local) or its URL (folder with meta.json, x/y/z.tif)")
    ap.add_argument("--r0", type=int, default=0, help="first row of the crop in segment pixels (default 0)")
    ap.add_argument("--c0", type=int, default=0, help="first column of the crop in segment pixels (default 0)")
    ap.add_argument("--size", type=int, default=512, help="crop side in segment pixels (default 512); ignored if --rows/--cols given")
    ap.add_argument("--rows", type=int, default=None, help="crop height (default: --size)")
    ap.add_argument("--cols", type=int, default=None, help="crop width (default: --size)")
    ap.add_argument("--out", required=True, help="output prefix; writes <out>.npy, <out>.tif, <out>.png")
    ap.add_argument("--weights", default=None, help="local checkpoint (.pt). Default: download from WEIGHTS_URL")
    ap.add_argument("--weights-url", default=None, help="override the download URL for the fine-tuned weights")
    ap.add_argument("--original-stos", action="store_true", help="use the original public stos weights (2x, no fine-tuning)")
    ap.add_argument("--no-sha-check", action="store_true", help="skip the sha256 check of a local --weights file")
    ap.add_argument("--tta", action="store_true", help="average 4 flip views (about 4x slower)")
    ap.add_argument("--upsample", type=float, default=2.0, help="trilinear upsampling factor (default 2.0, as trained)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--batch-size", type=int, default=None, help="windows per batch (default 4 on CPU, 12 on CUDA)")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for torch")
    ap.add_argument("--png-scale", default="percentile", choices=["percentile", "raw"], help="PNG contrast: 1-99 percentile (default) or raw 0-1")
    ap.add_argument("--cache-dir", default=None, help="where downloaded tifxyz files go (default: a temporary folder)")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    import torch

    t_start = time.time()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    batch = args.batch_size or (12 if device.type == "cuda" else 4)
    rows = args.rows if args.rows is not None else args.size
    cols = args.cols if args.cols is not None else args.size

    wpath, wlabel = resolve_weights(args)
    log(f"weights: {wpath.name} ({wlabel}); device: {device}")
    model, sm = load_model(wpath, device)

    tmp = Path(args.cache_dir) if args.cache_dir else Path(tempfile.mkdtemp(prefix="stos9um_"))
    tdir = get_tifxyz_dir(args.tifxyz, tmp)
    pts, valid_hw, normals = load_tifxyz(tdir, args.r0, args.c0, rows, cols)
    if not valid_hw.any():
        raise SystemExit("the selected crop has no valid surface points")
    oz, oy, ox = args.volume_origin
    pts = pts - np.array([oz, oy, ox], dtype=np.float32)  # full-scan coords -> coords inside the given volume
    vp = pts[valid_hw]
    vol = pick_level(open_volume(args.volume), args.level)
    Z, Y, X = vol.shape
    bz0 = max(0, int(np.floor(vp[:, 0].min())) - MARGIN)
    by0 = max(0, int(np.floor(vp[:, 1].min())) - MARGIN)
    bx0 = max(0, int(np.floor(vp[:, 2].min())) - MARGIN)
    bz1 = min(Z, int(np.ceil(vp[:, 0].max())) + MARGIN)
    by1 = min(Y, int(np.ceil(vp[:, 1].max())) + MARGIN)
    bx1 = min(X, int(np.ceil(vp[:, 2].max())) + MARGIN)
    if (bz1 <= bz0 or by1 <= by0 or bx1 <= bx0 or (vp.max(axis=0) < 0).any()
            or (vp.min(axis=0) >= np.array([Z, Y, X])).any()):
        raise SystemExit(f"the surface crop lies outside the volume (volume shape {(Z, Y, X)}, surface zyx range "
                         f"{vp.min(0).round(1).tolist()}..{vp.max(0).round(1).tolist()}). If --volume is a cropped "
                         "file, pass --volume-origin Z Y X.")
    t0 = time.time()
    ct = read_subvolume(vol, bz0, by0, bx0, bz1, by1, bx1)
    log(f"surface crop {valid_hw.shape}, {int(valid_hw.sum())} valid points; CT sub-volume {ct.shape} "
        f"at zyx origin {(bz0, by0, bx0)} ({time.time() - t0:.1f}s)")
    pts_local = pts.copy()
    pts_local[..., 0] -= bz0
    pts_local[..., 1] -= by0
    pts_local[..., 2] -= bx0

    prob, nwin = infer_surface(model, sm, ct, pts_local, normals, valid_hw, upsample_factor=args.upsample,
                               batch_size=batch, tta_flips=args.tta, device=device)
    files = save_outputs(prob, Path(args.out), args.png_scale)
    fin = np.isfinite(prob)
    info = {
        "weights": wlabel, "device": str(device), "upsample": args.upsample, "tta": bool(args.tta),
        "windows": nwin, "crop": {"r0": args.r0, "c0": args.c0, "rows": int(valid_hw.shape[0]), "cols": int(valid_hw.shape[1])},
        "valid_points": int(valid_hw.sum()), "scored_points": int(fin.sum()),
        "prob_percentiles": {str(q): round(float(np.percentile(prob[fin], q)), 4) for q in (1, 10, 50, 90, 99)} if fin.any() else {},
        "seconds_total": round(time.time() - t_start, 1), "outputs": files,
    }
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
