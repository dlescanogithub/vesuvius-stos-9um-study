#!/usr/bin/env python3
"""Discover and verify high-signal, non-overlapping 512x512 crops for Phase 3."""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
import fsspec
import numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
import tifffile
import zarr

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
OUT_DIR = Path(os.environ.get("OUT_DIR", "."))  # output dir for crops_p3.json / regions_p3.json / discovery_cache
CACHE = OUT_DIR / "discovery_cache"
CACHE.mkdir(parents=True, exist_ok=True)

SEG_SOURCES = {
    # --- PHerc1447 (GP, 8.640 um, vol 20250521151220, reserved z >= 16198) ---
    "PHerc1447_w058": {
        "scroll": "PHerc1447", "volume_id": "20250521151220", "px_um": 8.640, "z_max_safe": 16000,
        "volume": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc1447/segments/20260928183143-w058/mesh/20260928183143-on-20250521151220-8.64um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc1447/segments/20260928183143-w058/ink-detection/PHerc1447-20260928183143-8.64um-1.2m-116keV-volume-20250521151220-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc1447/segments/20260928183143-w058/ink-detection/PHerc1447-20260928183143-8.64um-1.2m-116keV-volume-20250521151220-20261117205746-argus-v3-tile384-stride192.tif",
        "split": "train", "max_crops": 4,
    },
    "PHerc1447_w060": {
        "scroll": "PHerc1447", "volume_id": "20250521151220", "px_um": 8.640, "z_max_safe": 16000,
        "volume": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc1447/segments/20260928183144-w060/mesh/20260928183144-on-20250521151220-8.64um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc1447/segments/20260928183144-w060/ink-detection/PHerc1447-20260928183144-8.64um-1.2m-116keV-volume-20250521151220-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc1447/segments/20260928183144-w060/ink-detection/PHerc1447-20260928183144-8.64um-1.2m-116keV-volume-20250521151220-20261117205746-argus-v3-tile384-stride192.tif",
        "split": "train", "max_crops": 3,
    },
    "PHerc1447_w062": {
        "scroll": "PHerc1447", "volume_id": "20250521151220", "px_um": 8.640, "z_max_safe": 16000,
        "volume": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc1447/segments/20260928183145-w062/mesh/20260928183145-on-20250521151220-8.64um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc1447/segments/20260928183145-w062/ink-detection/PHerc1447-20260928183145-8.64um-1.2m-116keV-volume-20250521151220-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc1447/segments/20260928183145-w062/ink-detection/PHerc1447-20260928183145-8.64um-1.2m-116keV-volume-20250521151220-20261117205746-argus-v3-tile384-stride192.tif",
        "split": "train", "max_crops": 3,
    },
    # --- PHerc0841 (non-GP, 9.366 um, vol 20250821151531) ---
    "PHerc0841_w00": {
        "scroll": "PHerc0841", "volume_id": "20250821151531", "px_um": 9.366, "z_max_safe": 99999,
        "volume": "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc0841/segments/20260220213127-w00/ink-detection/PHerc0841-20260220213127-9.366um-1.2m-113keV-volume-20250821151531-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc0841/segments/20260220213127-w00/ink-detection/PHerc0841-20260220213127-9.366um-1.2m-113keV-volume-20250821151531-20261117205746-argus-v3-tile384-stride192.tif",
        "split": "train", "max_crops": 4,
    },
    "PHerc0841_s1": {
        "scroll": "PHerc0841", "volume_id": "20250821151531", "px_um": 9.366, "z_max_safe": 99999,
        "volume": "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/mesh/20260220214732-on-20250821151531-9.366um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/ink-detection/PHerc0841-20260220214732-9.366um-1.2m-113keV-volume-20250821151531-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/ink-detection/PHerc0841-20260220214732-9.366um-1.2m-113keV-volume-20250821151531-20261117205746-argus-v3-tile384-stride192.tif",
        "split": "train", "max_crops": 3,
    },
    "PHerc0841_s2": {
        "scroll": "PHerc0841", "volume_id": "20250821151531", "px_um": 9.366, "z_max_safe": 99999,
        "volume": "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/mesh/20260221022814-on-20250821151531-9.366um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/ink-detection/PHerc0841-20260221022814-9.366um-1.2m-113keV-volume-20250821151531-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/ink-detection/PHerc0841-20260221022814-9.366um-1.2m-113keV-volume-20250821151531-20261117205746-argus-v3-tile384-stride192.tif",
        "split": "train", "max_crops": 3,
    },
    # --- PHerc0800 (GP, 8.640 um, vol 20250521135224) -> HELD OUT FOR CROSS-SCROLL VAL! ---
    "PHerc0800_s0": {
        "scroll": "PHerc0800", "volume_id": "20250521135224", "px_um": 8.640, "z_max_safe": 14000,
        "volume": "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc0800/segments/20251028213516-auto_grown_20251028213516907/mesh/20251028213516-on-20250521135224-8.64um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc0800/segments/20251028213516-auto_grown_20251028213516907/ink-detection/PHerc0800-20251028213516-8.64um-1.2m-116keV-volume-20250521135224-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc0800/segments/20251028213516-auto_grown_20251028213516907/ink-detection/PHerc0800-20251028213516-8.64um-1.2m-116keV-volume-20250521135224-20261117205746-argus-v3-tile384-stride192.tif",
        "split": "val", "max_crops": 1,
    },
    "PHerc0800_s1": {
        "scroll": "PHerc0800", "volume_id": "20250521135224", "px_um": 8.640, "z_max_safe": 14000,
        "volume": "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc0800/segments/20251028220042-auto_grown_20251028220042762/mesh/20251028220042-on-20250521135224-8.64um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc0800/segments/20251028220042-auto_grown_20251028220042762/ink-detection/PHerc0800-20251028220042-8.64um-1.2m-116keV-volume-20250521135224-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc0800/segments/20251028220042-auto_grown_20251028220042762/ink-detection/PHerc0800-20251028220042-8.64um-1.2m-116keV-volume-20250521135224-20261117205746-argus-v3-tile384-stride192.tif",
        "split": "val", "max_crops": 1,
    },
    "PHerc0800_s2": {
        "scroll": "PHerc0800", "volume_id": "20250521135224", "px_um": 8.640, "z_max_safe": 14000,
        "volume": "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr",
        "tifxyz": "PHerc0800/segments/20251028220955-auto_grown_20251028220955262/mesh/20251028220955-on-20250521135224-8.64um.tifxyz",
        "ref_type": "consensus_2t",
        "rv3": "PHerc0800/segments/20251028220955-auto_grown_20251028220955262/ink-detection/PHerc0800-20251028220955-8.64um-1.2m-116keV-volume-20250521135224-20261019111505-reader-v3-tile384-stride192.tif",
        "av3": "PHerc0800/segments/20251028220955-auto_grown_20251028220955262/ink-detection/PHerc0800-20251028220955-8.64um-1.2m-116keV-volume-20250521135224-20261117205746-argus-v3-tile384-stride192.tif",
        "split": "val", "max_crops": 1,
    },
    # --- PHerc0139 (non-GP, 9.362 um, REAL HUMAN LABELS! w039 stays 100% HELD-OUT!) ---
    "PHerc0139_w040": {
        "scroll": "PHerc0139", "volume_id": "20250728140407", "px_um": 9.362, "z_max_safe": 99999,
        "volume": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0139/segments/20250831000000-w040_2025083102/mesh/20250831000000-on-20250728140407-9.362um.tifxyz",
        "ref_type": "human_labels",
        "ink_zarr": "PHerc0139/segments/20250831000000-w040_2025083102/ink-labels/9.362um-volume-20250728140407/20260918/inklabels.zarr",
        "sup_zarr": "PHerc0139/segments/20250831000000-w040_2025083102/ink-labels/9.362um-volume-20250728140407/20260918/supervision.zarr",
        "split": "train", "max_crops": 4,
    },
    "PHerc0139_w041": {
        "scroll": "PHerc0139", "volume_id": "20250728140407", "px_um": 9.362, "z_max_safe": 99999,
        "volume": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0139/segments/20260108000000-w041_2026010816/mesh/20260108000000-on-20250728140407-9.362um.tifxyz",
        "ref_type": "human_labels",
        "ink_zarr": "PHerc0139/segments/20260108000000-w041_2026010816/ink-labels/9.362um-volume-20250728140407/20260918/inklabels.zarr",
        "sup_zarr": "PHerc0139/segments/20260108000000-w041_2026010816/ink-labels/9.362um-volume-20250728140407/20260918/supervision.zarr",
        "split": "train", "max_crops": 4,
    },
    "PHerc0139_w044": {
        "scroll": "PHerc0139", "volume_id": "20250728140407", "px_um": 9.362, "z_max_safe": 99999,
        "volume": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0139/segments/20260115000000-w044_2026011522/mesh/20260115000000-on-20250728140407-9.362um.tifxyz",
        "ref_type": "human_labels",
        "ink_zarr": "PHerc0139/segments/20260115000000-w044_2026011522/ink-labels/9.362um-volume-20250728140407/20260918/inklabels.zarr",
        "sup_zarr": "PHerc0139/segments/20260115000000-w044_2026011522/ink-labels/9.362um-volume-20250728140407/20260918/supervision.zarr",
        "split": "train", "max_crops": 4,
    },
    "PHerc0139_w035": {
        "scroll": "PHerc0139", "volume_id": "20250728140407", "px_um": 9.362, "z_max_safe": 99999,
        "volume": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        "tifxyz": "PHerc0139/segments/20260317000000-w035_2026031718/mesh/20260317000000-on-20250728140407-9.362um.tifxyz",
        "ref_type": "human_labels",
        "ink_zarr": "PHerc0139/segments/20260317000000-w035_2026031718/ink-labels/9.362um-volume-20250728140407/20260918/inklabels.zarr",
        "sup_zarr": "PHerc0139/segments/20260317000000-w035_2026031718/ink-labels/9.362um-volume-20250728140407/20260918/supervision.zarr",
        "split": "val", "max_crops": 2,
    },
}

def dl(rel: str, dst: Path):
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{S3}/{rel}", dst)

def mesh_stats(tdir: Path, r0: int, c0: int, sz: int = 512):
    meta = json.load(open(tdir / "meta.json"))
    sy, sx = float(meta["scale"][0]), float(meta["scale"][1])
    x_g = tifffile.imread(tdir / "x.tif").astype(np.float64)
    y_g = tifffile.imread(tdir / "y.tif").astype(np.float64)
    z_g = tifffile.imread(tdir / "z.tif").astype(np.float64)
    valid_g = ((x_g > 0) & (y_g > 0) & (z_g > 0) & np.isfinite(x_g) & np.isfinite(y_g) & np.isfinite(z_g)).astype(np.float64)
    rr = (np.arange(r0, r0 + sz, 8, dtype=np.float64) + 0.5) * sy - 0.5
    cc = (np.arange(c0, c0 + sz, 8, dtype=np.float64) + 0.5) * sx - 0.5
    RR, CC = np.meshgrid(rr, cc, indexing="ij")
    coords = np.stack([RR, CC], axis=0)
    z_hw = map_coordinates(z_g, coords, order=1, mode="nearest")
    v_hw = map_coordinates(valid_g, coords, order=1, mode="constant", cval=0.0) > 0.999
    if v_hw.mean() < 0.85:
        return None
    zmin, zmax = int(np.floor(z_hw[v_hw].min())), int(np.ceil(z_hw[v_hw].max()))
    return float(v_hw.mean()), zmin, zmax

crops_out = []
regions_out = []

for name, cfg in SEG_SOURCES.items():
    sdir = CACHE / name
    tdir = sdir / "tifxyz"
    for fn in ["meta.json", "x.tif", "y.tif", "z.tif"]:
        dl(f"{cfg['tifxyz']}/{fn}", tdir / fn)

    if cfg["ref_type"] == "consensus_2t":
        dl(cfg["rv3"], sdir / "rv3.tif")
        dl(cfg["av3"], sdir / "av3.tif")
        rv = np.array(Image.open(sdir / "rv3.tif"))
        av = np.array(Image.open(sdir / "av3.tif"))
        H, W = min(rv.shape[0], av.shape[0]), min(rv.shape[1], av.shape[1])
        rv, av = rv[:H, :W], av[:H, :W]
        nz = (rv > 10) & (av > 10)
        p_rv = np.percentile(rv[nz], [10, 35, 50, 90, 99]) if nz.any() else [0]*5
        p_av = np.percentile(av[nz], [10, 35, 50, 90, 99]) if nz.any() else [0]*5
        corr = float(np.corrcoef(rv[nz].ravel()[::100], av[nz].ravel()[::100])[0, 1]) if nz.sum() > 1000 else 0.0
        print(f"[{name}] shape={H}x{W} rv3_p={np.round(p_rv,1).tolist()} av3_p={np.round(p_av,1).tolist()} r={corr:.3f}", flush=True)

        # Score 512x512 grid tiles by high-confidence agreement ink
        cands = []
        for r0 in range(0, H - 512 + 1, 512):
            for c0 in range(0, W - 512 + 1, 512):
                sub_r = rv[r0:r0+512, c0:c0+512]
                sub_a = av[r0:r0+512, c0:c0+512]
                # high-confidence consensus ink fraction
                ink_both = float(((sub_r > 155) & (sub_a > 155)).mean())
                bg_both = float(((sub_r > 10) & (sub_r < 95) & (sub_a > 10) & (sub_a < 95)).mean())
                if ink_both < 0.03 or bg_both < 0.25:
                    continue
                ms = mesh_stats(tdir, r0, c0, 512)
                if ms is None:
                    continue
                vfrac, zmin, zmax = ms
                if zmax >= cfg["z_max_safe"]:
                    continue
                # score prefers rich ink + balanced background
                score = min(ink_both, 0.35) * min(bg_both, 0.65)
                cands.append((score, r0, c0, vfrac, zmin, zmax, ink_both, bg_both))
        cands.sort(reverse=True)
        picked = cands[:cfg["max_crops"]]
        print(f"  -> {len(cands)} valid tiles, picked {len(picked)}: {[(r,c,round(ib,3),z1,z2) for _,r,c,_,z1,z2,ib,_ in picked]}", flush=True)
        for idx, (_, r0, c0, vfrac, zmin, zmax, ib, bb) in enumerate(picked):
            cid = f"{cfg['split'][:2]}_{name.replace('PHerc','')}_{idx}"
            crops_out.append({"id": cid, "seg": name, "split": cfg["split"], "r0": r0, "c0": c0, "size": 512, "ink_frac": round(ib, 4), "z_range": [zmin, zmax]})
            regions_out.append({"scroll": cfg["scroll"], "volume_id": cfg["volume_id"], "z_range": [zmin, zmax], "note": f"{cfg['split'].upper()} {name} r0={r0} c0={c0}"})
    else:
        # human_labels via zarr on S3
        for tag, key in [("inklabels.zarr", cfg["ink_zarr"]), ("supervision.zarr", cfg["sup_zarr"])]:
            for sub in ["zarr.json", "0/zarr.json", "0/c/0/0"]:
                dl(f"{key}/{sub}", sdir / tag / sub)
        ink_z = zarr.open(str(sdir / "inklabels.zarr" / "0"), mode="r")
        sup_z = zarr.open(str(sdir / "supervision.zarr" / "0"), mode="r")
        ink = np.asarray(ink_z[:]) > 0
        sup = np.asarray(sup_z[:]) > 0
        H, W = ink.shape
        print(f"[{name}] HUMAN LABELS shape={H}x{W} sup_frac={sup.mean():.3f} ink_in_sup={(ink & sup).sum()/max(sup.sum(),1):.3f}", flush=True)
        cands = []
        for r0 in range(0, H - 512 + 1, 128):
            for c0 in range(0, W - 512 + 1, 128):
                s_sub = sup[r0:r0+512, c0:c0+512]
                sfrac = float(s_sub.mean())
                if sfrac < 0.15:
                    continue
                i_sub = ink[r0:r0+512, c0:c0+512] & s_sub
                ifrac = float(i_sub.sum() / max(s_sub.sum(), 1))
                if ifrac < 0.08 or ifrac > 0.70:
                    continue
                ms = mesh_stats(tdir, r0, c0, 512)
                if ms is None:
                    continue
                vfrac, zmin, zmax = ms
                score = sfrac * min(ifrac, 0.40) * min(1.0 - ifrac, 0.70)
                cands.append((score, r0, c0, vfrac, zmin, zmax, ifrac, sfrac))
        cands.sort(reverse=True)
        picked = []
        for cand in cands:
            _, r0, c0, *_ = cand
            if all(abs(r0 - pr) >= 448 or abs(c0 - pc) >= 448 for _, pr, pc, *_ in picked):
                picked.append(cand)
                if len(picked) >= cfg["max_crops"]:
                    break
        print(f"  -> {len(cands)} valid human-label tiles, picked {len(picked)}: {[(r,c,round(if_,3),round(sf_,2),z1,z2) for _,r,c,_,z1,z2,if_,sf_ in picked]}", flush=True)
        for idx, (_, r0, c0, vfrac, zmin, zmax, if_, sf_) in enumerate(picked):
            cid = f"{cfg['split'][:2]}_{name.replace('PHerc','')}_{idx}"
            hdir = OUT_DIR / "human_crops"
            hdir.mkdir(exist_ok=True)
            np.save(hdir / f"{cid}_ink.npy", ink[r0:r0+512, c0:c0+512].astype(np.uint8))
            np.save(hdir / f"{cid}_sup.npy", sup[r0:r0+512, c0:c0+512].astype(np.uint8))
            crops_out.append({"id": cid, "seg": name, "split": cfg["split"], "r0": r0, "c0": c0, "size": 512, "ink_frac": round(if_, 4), "sup_frac": round(sf_, 4), "z_range": [zmin, zmax]})
            regions_out.append({"scroll": cfg["scroll"], "volume_id": cfg["volume_id"], "z_range": [zmin, zmax], "note": f"{cfg['split'].upper()} {name} (human) r0={r0} c0={c0}"})

# Append exact same 3 held-out test crops as Phase 1 & Phase 2
TEST_CROPS = [
    {"id": "test_0211_cropA", "seg": "PHerc0211_test", "split": "test", "r0": 400,  "c0": 3900, "size": 512, "z_range": [7890, 8529]},
    {"id": "test_0211_cropB", "seg": "PHerc0211_test", "split": "test", "r0": 1024, "c0": 4096, "size": 512, "z_range": [8494, 9001]},
    {"id": "test_0139_w039",  "seg": "PHerc0139_w039", "split": "test", "r0": 4300, "c0": 2400, "size": 512, "z_range": [4322, 4956]},
]
crops_out.extend(TEST_CROPS)
regions_out.extend([
    {"scroll": "PHerc0211", "volume_id": "20250821151803", "z_range": [7890, 8529], "note": "TEST PHerc0211 cropA (Phase 1 exact) r0=400 c0=3900"},
    {"scroll": "PHerc0211", "volume_id": "20250821151803", "z_range": [8494, 9001], "note": "TEST PHerc0211 cropB (Phase 2 exact) r0=1024 c0=4096"},
    {"scroll": "PHerc0139", "volume_id": "20250728140407", "z_range": [4322, 4956], "note": "TEST PHerc0139 w039 (Phase 1 exact, human) r0=4300 c0=2400"},
])

(OUT_DIR / "crops_p3.json").write_text(json.dumps({"crops": crops_out}, indent=2))
(OUT_DIR / "regions_p3.json").write_text(json.dumps({"regions": regions_out}, indent=2))

n_tr = sum(1 for c in crops_out if c["split"] == "train")
n_va = sum(1 for c in crops_out if c["split"] == "val")
n_te = sum(1 for c in crops_out if c["split"] == "test")
print(f"\nDONE! Total crops: {len(crops_out)} (train={n_tr}, val={n_va}, test={n_te})")
