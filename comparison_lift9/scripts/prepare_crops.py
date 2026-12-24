#!/usr/bin/env python3
"""Rebuild the 8 eval crops (CT subvolume, surface points, normals, references, masks)
exactly as phase4/train_distill_9um_p4.py prepare_all_crops does, using locally cached
meshes/labels where available and streaming CT from the public S3 bucket.
Read-only with respect to ink3d_exp."""
from __future__ import annotations
import json, os, sys, time, shutil, urllib.request
from pathlib import Path
import numpy as np, tifffile, zarr, fsspec
from PIL import Image
from scipy.ndimage import map_coordinates

Image.MAX_IMAGE_PIXELS = None
S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
HERE = Path(__file__).resolve().parent.parent
EXP = HERE.parent / "ink3d_exp"
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)

SEG = {
 "PHerc0800_s0": dict(scroll="PHerc0800", volume="PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr",
   tifxyz="PHerc0800/segments/20251028213516-auto_grown_20251028213516907/mesh/20251028213516-on-20250521135224-8.64um.tifxyz", ref="consensus_2t",
   rv3="PHerc0800/segments/20251028213516-auto_grown_20251028213516907/ink-detection/PHerc0800-20251028213516-8.64um-1.2m-116keV-volume-20250521135224-20261019111505-reader-v3-tile384-stride192.tif",
   av3="PHerc0800/segments/20251028213516-auto_grown_20251028213516907/ink-detection/PHerc0800-20251028213516-8.64um-1.2m-116keV-volume-20250521135224-20261117205746-argus-v3-tile384-stride192.tif"),
 "PHerc0800_s1": dict(scroll="PHerc0800", volume="PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr",
   tifxyz="PHerc0800/segments/20251028220042-auto_grown_20251028220042762/mesh/20251028220042-on-20250521135224-8.64um.tifxyz", ref="consensus_2t",
   rv3="PHerc0800/segments/20251028220042-auto_grown_20251028220042762/ink-detection/PHerc0800-20251028220042-8.64um-1.2m-116keV-volume-20250521135224-20261019111505-reader-v3-tile384-stride192.tif",
   av3="PHerc0800/segments/20251028220042-auto_grown_20251028220042762/ink-detection/PHerc0800-20251028220042-8.64um-1.2m-116keV-volume-20250521135224-20261117205746-argus-v3-tile384-stride192.tif"),
 "PHerc0800_s2": dict(scroll="PHerc0800", volume="PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr",
   tifxyz="PHerc0800/segments/20251028220955-auto_grown_20251028220955262/mesh/20251028220955-on-20250521135224-8.64um.tifxyz", ref="consensus_2t",
   rv3="PHerc0800/segments/20251028220955-auto_grown_20251028220955262/ink-detection/PHerc0800-20251028220955-8.64um-1.2m-116keV-volume-20250521135224-20261019111505-reader-v3-tile384-stride192.tif",
   av3="PHerc0800/segments/20251028220955-auto_grown_20251028220955262/ink-detection/PHerc0800-20251028220955-8.64um-1.2m-116keV-volume-20250521135224-20261117205746-argus-v3-tile384-stride192.tif"),
 "PHerc0139_w035": dict(scroll="PHerc0139", volume="PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
   tifxyz="PHerc0139/segments/20260317000000-w035_2026031718/mesh/20260317000000-on-20250728140407-9.362um.tifxyz", ref="human_labels"),
 "PHerc0211_test": dict(scroll="PHerc0211", volume="PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr",
   tifxyz="PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz", ref="reader_v3",
   rv3="PHerc0211/segments/20261028201525-crop1711-lines123-v9/ink-detection/PHerc0211-20261028201525-9.362um-1.2m-113keV-volume-20250821151803-20261019111505-reader-v3-tile384-stride192.tif"),
 "PHerc0139_w039": dict(scroll="PHerc0139", volume="PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
   tifxyz="PHerc0139/segments/20260302000000-w039_2026030210/mesh/20260302000000-on-20250728140407-9.362um.tifxyz", ref="human_labels"),
}
EVAL_IDS = ["test_0139_w039","va_0139_w035_0","va_0139_w035_1","test_0211_cropA","test_0211_cropB","va_0800_s0_0","va_0800_s1_0","va_0800_s2_0"]

def load_tifxyz_crop(tifxyz_dir, r0, c0, size=512):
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
    pts = np.stack([z_hw, y_hw, x_hw], axis=-1).astype(np.float32)
    n = np.cross(np.gradient(pts, axis=0), np.gradient(pts, axis=1))
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n_unit = np.where(norm > 1e-6, n / np.maximum(norm, 1e-6), 0.0).astype(np.float32)
    return pts, v_hw, n_unit

def calib(rv_u8, av_u8):
    rv = rv_u8.astype(np.float32); av = av_u8.astype(np.float32)
    lo_r = max(72.0, float(np.percentile(rv[rv > 10], 35))) if (rv > 10).any() else 72.0
    lo_a = max(48.0, float(np.percentile(av[av > 10], 35))) if (av > 10).any() else 48.0
    y_r = np.clip((rv - lo_r) / max(185.0 - lo_r, 20.0), 0.0, 1.0)
    y_a = np.clip((av - lo_a) / max(220.0 - lo_a, 25.0), 0.0, 1.0)
    return np.sqrt(y_r * y_a).astype(np.float32)

def main():
    crops = {c["id"]: c for c in json.load(open(EXP / "phase3" / "crops_p3.json"))["crops"]}
    zc = {}
    summary = {}
    for cid in EVAL_IDS:
        c = crops[cid]; seg = c["seg"]; src = SEG[seg]
        r0, c0, sz = c["r0"], c["c0"], c["size"]
        sdir = DATA / seg; tdir = sdir / "tifxyz"; tdir.mkdir(parents=True, exist_ok=True)
        local_opts = [EXP / "phase3" / "discovery_cache" / seg / "tifxyz"]
        if seg == "PHerc0139_w039": local_opts.append(EXP / "data" / "PHerc0139" / "tifxyz")
        if seg == "PHerc0211_test": local_opts.append(EXP / "data" / "PHerc0211" / "tifxyz")
        for fn in ["meta.json", "x.tif", "y.tif", "z.tif"]:
            p = tdir / fn
            if p.exists(): continue
            loc = next((o / fn for o in local_opts if (o / fn).exists()), None)
            if loc: shutil.copy(loc, p)
            else: urllib.request.urlretrieve(f"{S3}/{src['tifxyz']}/{fn}", p)
        if src["ref"] == "consensus_2t":
            for key, fn in (("rv3", "rv3.tif"), ("av3", "av3.tif")):
                p = sdir / fn
                if not p.exists():
                    loc = EXP / "phase3" / "discovery_cache" / seg / fn
                    if loc.exists(): shutil.copy(loc, p)
                    else: urllib.request.urlretrieve(f"{S3}/{src[key]}", p)
            rv = np.array(Image.open(sdir / "rv3.tif"))[r0:r0+sz, c0:c0+sz]
            av = np.array(Image.open(sdir / "av3.tif"))[r0:r0+sz, c0:c0+sz]
            ref_cont = calib(rv, av); ref_bin = (rv > 155) & (av > 155)
            extra = np.ones((sz, sz), bool)
        elif src["ref"] == "reader_v3":
            p = sdir / "rv3.tif"
            if not p.exists():
                loc = EXP / "data" / "PHerc0211" / "reader_v3.tif"
                if loc.exists(): shutil.copy(loc, p)
                else: urllib.request.urlretrieve(f"{S3}/{src['rv3']}", p)
            rv = np.array(Image.open(p))[r0:r0+sz, c0:c0+sz]
            ref_cont = rv.astype(np.float32) / 255.0; ref_bin = rv > 160
            extra = np.ones((sz, sz), bool)
        else:
            if cid == "test_0139_w039":
                ink = np.load(EXP / "data" / "PHerc0139" / "ink_crop.npy")[:sz, :sz]
                sup = np.load(EXP / "data" / "PHerc0139" / "sup_crop.npy")[:sz, :sz]
            else:
                ink = np.load(EXP / "phase3" / "human_crops" / f"{cid}_ink.npy")[:sz, :sz]
                sup = np.load(EXP / "phase3" / "human_crops" / f"{cid}_sup.npy")[:sz, :sz]
            ref_bin = ink > 0; ref_cont = ref_bin.astype(np.float32)
            extra = sup > 0
        pts, valid_hw, nrm = load_tifxyz_crop(tdir, r0, c0, sz)
        eval_mask = valid_hw & extra
        vp = pts[valid_hw]; margin = 68
        b0 = [max(0, int(np.floor(vp[:, a].min())) - margin) for a in range(3)]
        b1 = [int(np.ceil(vp[:, a].max())) + margin for a in range(3)]
        ctp = DATA / f"ct_{cid}.npy"
        if ctp.exists():
            ct = np.load(ctp)
        else:
            if src["volume"] not in zc:
                zc[src["volume"]] = zarr.open(fsspec.get_mapper(f"{S3}/{src['volume']}/0"), mode="r")
            arr = zc[src["volume"]]
            b1 = [min(b1[a], arr.shape[a]) for a in range(3)]
            t0 = time.time()
            raw = np.asarray(arr[b0[0]:b1[0], b0[1]:b1[1], b0[2]:b1[2]])
            if raw.dtype == np.uint8: ct = raw
            elif raw.dtype == np.uint16: ct = (raw >> 8).astype(np.uint8)
            else: ct = np.clip(raw * 255.0, 0, 255).astype(np.uint8)
            np.save(ctp, ct)
            print(f"fetched {cid} {ct.shape} raw dtype {raw.dtype} in {time.time()-t0:.1f}s", flush=True)
        pts_local = pts.copy()
        for a in range(3): pts_local[..., a] -= b0[a]
        np.savez_compressed(DATA / f"crop_{cid}.npz", ct_u8=ct, pts_local=pts_local, valid_hw=valid_hw,
                            eval_mask=eval_mask, normals=nrm, ref_cont=ref_cont, ref_bin=ref_bin,
                            origin_zyx=np.array(b0))
        saved_ref = np.load(EXP / "phase4" / "preds" / f"{cid}_ref.npy")
        ref_match = bool(np.array_equal(saved_ref, ref_cont))
        summary[cid] = dict(seg=seg, ct_shape=list(ct.shape), origin_zyx=b0, n_eval=int(eval_mask.sum()),
                            pos_rate=float(ref_bin[eval_mask].mean()), ref_type=src["ref"], ref_matches_phase4=ref_match)
        print(cid, summary[cid], flush=True)
    json.dump(summary, open(HERE / "crops_summary.json", "w"), indent=1)

if __name__ == "__main__":
    main()
