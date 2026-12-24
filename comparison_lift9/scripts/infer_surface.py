#!/usr/bin/env python3
"""Surface (d=0) sliding-window inference for stos-format checkpoints on the 8 eval crops.

Geometry / window enumeration / Gaussian logit blending / field sampling are copied from
ink3d_exp/phase4/train_distill_9um_p4.py::infer_crop (which uses sigma = side/4).
Options added for this comparison:
  --side        window side (default: checkpoint view_side = 128); step = side/2
  --sigma-div   Gaussian sigma = side / sigma_div (phase 3-5 code: 4; upstream stos.infer & Lift9: 8)
  --validity    'voxel' (phase code: ct > 0.005) or 'tile' (upstream/Lift9: 8x8 y/x tile any-nonzero)
  --upsample    1 or 2 (2 = per-window trilinear 2x, as in phase 3-5)
  --tta         none | flip4 (phase-4 TTA: identity + flips of axes (1,), (2,), (1,2))
Runs on CPU (fp32) or CUDA (bf16 autocast, as phase 4).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stos_model


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = stos_model.config_from_settings(ck["settings"])
    m = stos_model.stos(cfg)
    m.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["teacher"].items()}, strict=True)
    return m.to(device).eval()


def tile_validity(raw_DHW: torch.Tensor, tile: int = 8) -> torch.Tensor:
    D, H, W = raw_DHW.shape
    holds = raw_DHW.reshape(D, H // tile, tile, W // tile, tile).amax(dim=(2, 4)) != 0
    return holds.repeat_interleave(tile, dim=1).repeat_interleave(tile, dim=2)


def infer_crop(model, crop, *, side, step, sigma_div, validity, upsample_factor, tta, device, batch_size):
    stride = model.config.field_stride
    reach = float(side - stride)
    ct_u8 = crop["ct_u8"]
    ct_gpu = torch.from_numpy(ct_u8).to(device=device, dtype=torch.float32) / 255.0
    if validity == "voxel":
        val_gpu = ct_gpu > 0.005
    else:
        # tile validity on the raw uint8 volume (tiles aligned to the subvolume origin; see notes)
        # upstream aligns 8x8 tiles to the GLOBAL volume grid; pad so tile borders match global coords
        oz, oy, ox = [int(v) for v in crop["origin_zyx"]]
        py0, px0 = oy % 8, ox % 8
        D0, H0, W0 = ct_u8.shape
        py1, px1 = (-(H0 + py0)) % 8, (-(W0 + px0)) % 8
        padded = np.pad(ct_u8, ((0, 0), (py0, py1), (px0, px1)))
        vt = tile_validity(torch.from_numpy(padded).to(device))
        val_gpu = vt[:, py0:py0 + H0, px0:px0 + W0].contiguous()
    Dz, Dy, Dx = ct_gpu.shape
    valid_hw = crop["valid_hw"]; H, W = valid_hw.shape
    pts_p3 = crop["pts_local"][valid_hw] * upsample_factor
    nrm_p3 = crop["normals"][valid_hw] * upsample_factor
    P = len(pts_p3)
    cell_p3 = np.floor(pts_p3 / step).astype(np.int64)
    rem_p3 = pts_p3 - step * cell_p3
    max_back = int(reach) // step
    cell_min = cell_p3.min(axis=0); cell_max = cell_p3.max(axis=0)
    span = cell_max - cell_min + 1
    rel_c = cell_p3 - cell_min
    keys_p = (rel_c[:, 0] * span[1] + rel_c[:, 1]) * span[2] + rel_c[:, 2]
    order = np.argsort(keys_p, kind="mergesort")
    keys_sorted = keys_p[order]; pts_sorted = pts_p3[order]; nrm_sorted = nrm_p3[order]
    win_set = set()
    for p_c, p_r in zip(cell_p3, rem_p3):
        b = [min(max_back, int((reach - p_r[a]) // step)) for a in range(3)]
        for dz in range(b[0] + 1):
            for dy in range(b[1] + 1):
                for dx in range(b[2] + 1):
                    win_set.add((int(p_c[0] - dz), int(p_c[1] - dy), int(p_c[2] - dx)))
    windows = sorted(win_set)
    d_offsets = [0.0]
    totals = {d: np.zeros(P) for d in d_offsets}; weights = {d: np.zeros(P) for d in d_offsets}
    sigma = side / float(sigma_div); half = (side - 1) / 2.0
    raw_side = int(round(side / upsample_factor))
    tta_modes = [(), (1,), (2,), (1, 2)] if tta == "flip4" else [()]
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch_w = windows[i:i + batch_size]; B = len(batch_w)
            origins = np.array(batch_w, dtype=np.int64) * step
            ct_raw = torch.zeros((B, raw_side, raw_side, raw_side), dtype=torch.float32, device=device)
            val_raw = torch.zeros((B, raw_side, raw_side, raw_side), dtype=torch.bool, device=device)
            for k in range(B):
                oz, oy, ox = [int(round(origins[k, a] / upsample_factor)) for a in range(3)]
                sz0, sy0, sx0 = max(0, oz), max(0, oy), max(0, ox)
                sz1, sy1, sx1 = min(Dz, oz + raw_side), min(Dy, oy + raw_side), min(Dx, ox + raw_side)
                if sz1 > sz0 and sy1 > sy0 and sx1 > sx0:
                    ct_raw[k, sz0-oz:sz1-oz, sy0-oy:sy1-oy, sx0-ox:sx1-ox] = ct_gpu[sz0:sz1, sy0:sy1, sx0:sx1]
                    val_raw[k, sz0-oz:sz1-oz, sy0-oy:sy1-oy, sx0-ox:sx1-ox] = val_gpu[sz0:sz1, sy0:sy1, sx0:sx1]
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
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    f_out = model(c_in, v_in, sp_B).float()
                if flips:
                    f_out = torch.flip(f_out, dims=tuple(a + 1 for a in flips))
                field_acc = f_out if field_acc is None else field_acc + f_out
            field_BCDHW = field_acc / float(len(tta_modes))
            rel_w = np.array(batch_w, dtype=np.int64) - cell_min
            n_back = max_back + 1
            offs = np.arange(n_back, dtype=np.int64)
            oz_g, oy_g = np.meshgrid(offs, offs, indexing="ij"); oz_g = oz_g.ravel(); oy_g = oy_g.ravel()
            z_idx = rel_w[:, None, 0] + oz_g[None, :]; y_idx = rel_w[:, None, 1] + oy_g[None, :]
            x0 = np.clip(rel_w[:, None, 2], 0, span[2] - 1); x1 = np.clip(rel_w[:, None, 2] + max_back, 0, span[2] - 1)
            ok = (z_idx >= 0) & (z_idx < span[0]) & (y_idx >= 0) & (y_idx < span[1])
            z_c = np.clip(z_idx, 0, span[0]-1); y_c = np.clip(y_idx, 0, span[1]-1)
            lo_k = (z_c * span[1] + y_c) * span[2] + x0; hi_k = (z_c * span[1] + y_c) * span[2] + x1
            left = np.searchsorted(keys_sorted, lo_k, side="left")
            right = np.where(ok, np.searchsorted(keys_sorted, hi_k, side="right"), left)
            for k in range(B):
                slices = [np.arange(a, b, dtype=np.int64) for a, b in zip(left[k], right[k]) if b > a]
                if not slices: continue
                pos_Q = np.concatenate(slices)
                orig_3 = origins[k].astype(np.float64)
                for d in d_offsets:
                    vox_np = (pts_sorted[pos_Q] + d * nrm_sorted[pos_Q]) - orig_3
                    inside = ((vox_np >= 0.0) & (vox_np <= reach)).all(axis=1)
                    if not inside.any(): continue
                    pos_I = pos_Q[inside]; v_np_I = vox_np[inside].astype(np.float32)
                    v_I = torch.from_numpy(v_np_I).to(device)
                    near = torch.floor(v_I + 0.5).long().clamp(0, side - 1)
                    seen = val_BDHW[k, near[:, 0], near[:, 1], near[:, 2]]
                    if not seen.any(): continue
                    seen_np = seen.cpu().numpy(); idx_S = order[pos_I[seen_np]]
                    feat = stos_model.sample_field(field_BCDHW[k], v_I[seen], stride)
                    logit = stos_model.ink_logits(model.ink, feat).cpu().numpy().astype(np.float64)
                    g = np.exp(-((v_np_I[seen_np].astype(np.float64) - half) ** 2) / (2.0 * sigma ** 2)).prod(axis=-1)
                    totals[d][idx_S] += g * logit; weights[d][idx_S] += g
    p_hw = np.full((H, W), np.nan, dtype=np.float32)
    seen_p = weights[0.0] > 0
    out_p = np.full(P, np.nan, dtype=np.float32)
    out_p[seen_p] = (1.0 / (1.0 + np.exp(-np.clip(totals[0.0][seen_p] / weights[0.0][seen_p], -40.0, 40.0)))).astype(np.float32)
    p_hw[valid_hw] = out_p
    return p_hw, len(windows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--crops", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--side", type=int, default=None)
    ap.add_argument("--sigma-div", type=float, default=4.0)
    ap.add_argument("--validity", choices=["voxel", "tile"], default="voxel")
    ap.add_argument("--upsample", type=float, default=1.0)
    ap.add_argument("--tta", choices=["none", "flip4"], default="none")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out-dir", default=str(HERE.parent / "preds"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(a.ckpt, device)
    side = a.side or model.config.view_side
    step = side // 2
    out = Path(a.out_dir); out.mkdir(exist_ok=True)
    log = {}
    for cid in a.crops:
        z = np.load(HERE.parent / "data" / f"crop_{cid}.npz")
        crop = {k: z[k] for k in z.files}
        t0 = time.time()
        p, nw = infer_crop(model, crop, side=side, step=step, sigma_div=a.sigma_div, validity=a.validity,
                           upsample_factor=a.upsample, tta=a.tta, device=device, batch_size=a.batch_size)
        np.save(out / f"{cid}_{a.tag}_d0.npy", p)
        log[cid] = dict(windows=nw, seconds=round(time.time() - t0, 1), device=str(device))
        print(a.tag, cid, log[cid], flush=True)
    lp = out / f"log_{a.tag}.json"
    old = json.load(open(lp)) if lp.exists() else {}
    old.update(log); json.dump(old, open(lp, "w"), indent=1)

if __name__ == "__main__":
    main()
