#!/usr/bin/env python3
"""Discover 12-15 empty/low-ink (<2% ink) negative-mining 512x512 crops from Phase 3 cached training segments."""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
import tifffile
import zarr

Image.MAX_IMAGE_PIXELS = None

P3_DIR = Path(os.environ.get("P3_DIR", "."))  # dir holding crops_p3.json, regions_p3.json and discovery_cache/
CACHE = P3_DIR / "discovery_cache"
P5_DIR = Path(os.environ.get("P5_DIR", "."))  # output dir for crops_p5.json / regions_p5.json / human_crops/
HDIR = P5_DIR / "human_crops"
HDIR.mkdir(parents=True, exist_ok=True)

TRAIN_SEGS = {
    "PHerc1447_w058": {"scroll": "PHerc1447", "volume_id": "20250521151220", "z_max_safe": 16000, "ref_type": "consensus_2t", "max_neg": 2},
    "PHerc1447_w060": {"scroll": "PHerc1447", "volume_id": "20250521151220", "z_max_safe": 16000, "ref_type": "consensus_2t", "max_neg": 3},
    "PHerc1447_w062": {"scroll": "PHerc1447", "volume_id": "20250521151220", "z_max_safe": 16000, "ref_type": "consensus_2t", "max_neg": 3},
    "PHerc0841_w00":  {"scroll": "PHerc0841", "volume_id": "20250427234848", "z_max_safe": 99999, "ref_type": "consensus_2t", "max_neg": 2},
    "PHerc0841_s1":   {"scroll": "PHerc0841", "volume_id": "20250427234848", "z_max_safe": 99999, "ref_type": "consensus_2t", "max_neg": 2},
    "PHerc0841_s2":   {"scroll": "PHerc0841", "volume_id": "20250427234848", "z_max_safe": 99999, "ref_type": "consensus_2t", "max_neg": 1},
    "PHerc0139_w040": {"scroll": "PHerc0139", "volume_id": "20250728140407", "z_max_safe": 99999, "ref_type": "human_labels", "max_neg": 2},
    "PHerc0139_w041": {"scroll": "PHerc0139", "volume_id": "20250728140407", "z_max_safe": 99999, "ref_type": "human_labels", "max_neg": 2},
    "PHerc0139_w044": {"scroll": "PHerc0139", "volume_id": "20250728140407", "z_max_safe": 99999, "ref_type": "human_labels", "max_neg": 1},
}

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
    if v_hw.mean() < 0.88:
        return None
    zmin, zmax = int(np.floor(z_hw[v_hw].min())), int(np.ceil(z_hw[v_hw].max()))
    return float(v_hw.mean()), zmin, zmax

crops_p3 = json.loads((P3_DIR / "crops_p3.json").read_text())["crops"]
regions_p3 = json.loads((P3_DIR / "regions_p3.json").read_text())["regions"]

# Build lookup of existing (r0, c0) per segment
existing = {}
for c in crops_p3:
    existing.setdefault(c["seg"], []).append((c["r0"], c["c0"]))

new_crops = []
new_regions = []

for name, cfg in TRAIN_SEGS.items():
    sdir = CACHE / name
    tdir = sdir / "tifxyz"
    taken = list(existing.get(name, []))

    if cfg["ref_type"] == "consensus_2t":
        rv = np.array(Image.open(sdir / "rv3.tif"))
        av = np.array(Image.open(sdir / "av3.tif"))
        H, W = min(rv.shape[0], av.shape[0]), min(rv.shape[1], av.shape[1])
        rv, av = rv[:H, :W], av[:H, :W]
        cands = []
        for r0 in range(0, H - 512 + 1, 512):
            for c0 in range(0, W - 512 + 1, 512):
                if any(abs(r0 - pr) < 512 and abs(c0 - pc) < 512 for pr, pc in taken):
                    continue
                sub_r = rv[r0:r0+512, c0:c0+512]
                sub_a = av[r0:r0+512, c0:c0+512]
                # Require real papyrus signal (both > 10) and near-zero ink
                nonzero = float(((sub_r > 10) & (sub_a > 10)).mean())
                if nonzero < 0.85:
                    continue
                ink_any = float(((sub_r > 130) | (sub_a > 130)).mean())
                ink_both = float(((sub_r > 155) & (sub_a > 155)).mean())
                bg_clean = float(((sub_r > 10) & (sub_r < 95) & (sub_a > 10) & (sub_a < 95)).mean())
                if ink_both > 0.005 or ink_any > 0.02 or bg_clean < 0.70:
                    continue
                ms = mesh_stats(tdir, r0, c0, 512)
                if ms is None:
                    continue
                vfrac, zmin, zmax = ms
                if zmax >= cfg["z_max_safe"]:
                    continue
                # Prefer clean papyrus background with lowest ink_any and high valid fraction
                score = bg_clean * vfrac - 5.0 * ink_any
                cands.append((score, r0, c0, vfrac, zmin, zmax, ink_both, ink_any, bg_clean))
        cands.sort(reverse=True)
        picked = []
        for cand in cands:
            _, r0, c0, *_ = cand
            if all(abs(r0 - pr) >= 512 or abs(c0 - pc) >= 512 for pr, pc in taken):
                picked.append(cand)
                taken.append((r0, c0))
                if len(picked) >= cfg["max_neg"]:
                    break
        print(f"[GP NEG {name}] cands={len(cands)} picked={len(picked)} -> {[(r,c,round(ia,4),round(bg,2),z1,z2) for _,r,c,_,z1,z2,_,ia,bg in picked]}")
        for idx, (_, r0, c0, vfrac, zmin, zmax, ib, ia, bg) in enumerate(picked):
            cid = f"neg_{name.replace('PHerc','')}_{idx}"
            new_crops.append({
                "id": cid, "seg": name, "split": "train", "is_negmine": True,
                "r0": r0, "c0": c0, "size": 512, "ink_frac": round(ib, 4), "ink_any": round(ia, 4),
                "z_range": [zmin, zmax],
            })
            new_regions.append({
                "scroll": cfg["scroll"], "volume_id": cfg["volume_id"],
                "z_range": [zmin, zmax], "note": f"TRAIN NEGMINE {name} r0={r0} c0={c0}",
            })
    else:
        ink = np.asarray(zarr.open(str(sdir / "inklabels.zarr" / "0"), mode="r")[:]) > 0
        sup = np.asarray(zarr.open(str(sdir / "supervision.zarr" / "0"), mode="r")[:]) > 0
        H, W = ink.shape
        cands = []
        for r0 in range(0, H - 512 + 1, 128):
            for c0 in range(0, W - 512 + 1, 128):
                if any(abs(r0 - pr) < 448 and abs(c0 - pc) < 448 for pr, pc in taken):
                    continue
                s_sub = sup[r0:r0+512, c0:c0+512]
                sfrac = float(s_sub.mean())
                if sfrac < 0.05:
                    continue
                i_sub = ink[r0:r0+512, c0:c0+512] & s_sub
                ifrac = float(i_sub.sum() / max(s_sub.sum(), 1))
                if ifrac >= 0.02:
                    continue
                ms = mesh_stats(tdir, r0, c0, 512)
                if ms is None:
                    continue
                vfrac, zmin, zmax = ms
                score = sfrac * vfrac - 10.0 * ifrac
                cands.append((score, r0, c0, vfrac, zmin, zmax, ifrac, sfrac))
        cands.sort(reverse=True)
        picked = []
        for cand in cands:
            _, r0, c0, *_ = cand
            if all(abs(r0 - pr) >= 448 or abs(c0 - pc) >= 448 for pr, pc in taken):
                picked.append(cand)
                taken.append((r0, c0))
                if len(picked) >= cfg["max_neg"]:
                    break
        print(f"[HU NEG {name}] cands={len(cands)} picked={len(picked)} -> {[(r,c,round(if_,4),round(sf_,2),z1,z2) for _,r,c,_,z1,z2,if_,sf_ in picked]}")
        for idx, (_, r0, c0, vfrac, zmin, zmax, if_, sf_) in enumerate(picked):
            cid = f"neg_{name.replace('PHerc','')}_{idx}"
            np.save(HDIR / f"{cid}_ink.npy", ink[r0:r0+512, c0:c0+512].astype(np.uint8))
            np.save(HDIR / f"{cid}_sup.npy", sup[r0:r0+512, c0:c0+512].astype(np.uint8))
            new_crops.append({
                "id": cid, "seg": name, "split": "train", "is_negmine": True,
                "r0": r0, "c0": c0, "size": 512, "ink_frac": round(if_, 4), "sup_frac": round(sf_, 4),
                "z_range": [zmin, zmax],
            })
            new_regions.append({
                "scroll": cfg["scroll"], "volume_id": cfg["volume_id"],
                "z_range": [zmin, zmax], "note": f"TRAIN NEGMINE {name} (human) r0={r0} c0={c0}",
            })

crops_p5 = crops_p3 + new_crops
regions_p5 = regions_p3 + new_regions

(P5_DIR / "crops_p5.json").write_text(json.dumps({"crops": crops_p5}, indent=2))
(P5_DIR / "regions_p5.json").write_text(json.dumps({"regions": regions_p5}, indent=2))
print(f"\nTOTAL Phase 5 crops: {len(crops_p5)} (orig 40 + {len(new_crops)} negmine)")
