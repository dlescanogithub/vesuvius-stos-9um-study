#!/usr/bin/env python3
"""Score all configs on the 8 crops; paired differences with spatial block bootstrap (PLAN.md).

Fast exact version (2026-12-23): bootstrap replicates use pixel weights = number of times the pixel's
64x64 block was drawn; weighted AUC / AP computed from cumulative sums over tied-score groups.
Method unchanged from PLAN.md: 64x64 blocks (8x8 per crop), resample blocks within each crop,
2000 reps, seed 0, same resample lists (np.random.default_rng(0) per crop), percentile 95% CI.
"""
import json, os, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent.parent
EXP = HERE.parent / "ink3d_exp"
GPU = HERE / "gpu_out" / "preds_gpu"
IDS = ["test_0139_w039","va_0139_w035_0","va_0139_w035_1","test_0211_cropA","test_0211_cropB","va_0800_s0_0","va_0800_s1_0","va_0800_s2_0"]
GROUPS = {"all8": IDS, "PHerc0211_AB": ["test_0211_cropA","test_0211_cropB"],
          "PHerc0800": ["va_0800_s0_0","va_0800_s1_0","va_0800_s2_0"],
          "PHerc0139": ["test_0139_w039","va_0139_w035_0","va_0139_w035_1"]}
LIFT_SRC = "gpu"
NB = 2000
NPROC = 6

CFG = {
 "A_stos_native": lambda c: EXP/"phase3"/"preds"/f"{c}_zeroshot_1x_d0.npy",
 "B_stos_2x": lambda c: EXP/"phase3"/"preds"/f"{c}_zeroshot_2x_d0.npy",
 "C_p4s2": lambda c: EXP/"phase4"/"preds"/f"{c}_p4_stage2_human_sharpen_d0.npy",
 "D_p4s2_tta4": lambda c: EXP/"phase4"/"preds"/f"{c}_p4_stage2_human_sharpen_tta4_d0.npy",
 "L1_lift9_256_official": lambda c: GPU/f"{c}_L1_lift9_256_official_d0.npy",
 "L2_lift9_128_matched": lambda c: GPU/f"{c}_L2_lift9_128_matched_d0.npy",
 "L3_lift9_128_matched_tta4": lambda c: GPU/f"{c}_L3_lift9_128_matched_tta4_d0.npy",
 "L4_lift9_128_matched_2x": lambda c: GPU/f"{c}_L4_lift9_128_matched_2x_d0.npy",
 "S1_stos_256_official": lambda c: GPU/f"{c}_S1_stos_256_official_d0.npy",
}

def block_ids(shape=(512,512), b=64):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return ((yy // b) * (shape[1] // b) + (xx // b)).astype(int)
BID = block_ids()
NBLK = int(BID.max()) + 1

def resamples_for(c):
    rr = np.random.default_rng(0)   # same as the original script: seed 0 restarted for each crop
    return rr.integers(0, NBLK, size=(NB, NBLK))

def load_crop(c):
    z = np.load(HERE/"data"/f"crop_{c}.npz")
    d = {"eval": z["eval_mask"], "y": z["ref_bin"].astype(int), "ref_cont": z["ref_cont"], "p": {}}
    for k, f in CFG.items():
        if Path(f(c)).exists():
            d["p"][k] = np.load(f(c))
    return d

# ---------- weighted metrics ----------
def prep(y, s, blocks):
    """Sort ascending by score once; return arrays and tie-group start indices."""
    o = np.argsort(s, kind="mergesort")
    s_s = s[o]; y_s = y[o].astype(np.float64); b_s = blocks[o]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(s_s) != 0) + 1])
    return y_s, b_s, starts

def weighted_auc_ap(y_s, b_s, starts, w_pix):
    wp = np.add.reduceat(w_pix * y_s, starts)          # positive weight per tie group (ascending)
    wn = np.add.reduceat(w_pix * (1.0 - y_s), starts)  # negative weight per tie group
    P = wp.sum(); N = wn.sum()
    if P <= 0 or N <= 0:
        return np.nan, np.nan
    neg_below = np.concatenate([[0.0], np.cumsum(wn)[:-1]])
    auc = np.sum(wp * (neg_below + 0.5 * wn)) / (P * N)
    # AP: descending order = reverse groups
    tps = np.cumsum(wp[::-1]); fps = np.cumsum(wn[::-1])
    recall = tps / P
    prec = tps / np.maximum(tps + fps, 1e-300)
    drec = np.diff(np.concatenate([[0.0], recall]))
    ap = np.sum(drec * prec)
    return auc, ap

def boot_crop_config(args):
    c, k = args
    d = load_crop(c)
    p = d["p"][k]
    m = d["eval"] & np.isfinite(p)
    idx = np.flatnonzero(m.ravel())
    blocks = BID.ravel()[idx]
    y = d["y"].ravel()[idx]; s = p.ravel()[idx].astype(np.float64)
    y_s, b_s, starts = prep(y, s, blocks)
    rs = resamples_for(c)
    aucs = np.full(NB, np.nan); aps = np.full(NB, np.nan)
    for r in range(NB):
        bw = np.bincount(rs[r], minlength=NBLK).astype(np.float64)
        aucs[r], aps[r] = weighted_auc_ap(y_s, b_s, starts, bw[b_s])
    return c, k, aucs, aps

def check_against_sklearn():
    """Compare weighted metrics with sklearn on explicit block-resampled arrays, 5 reps, 2 crops, several configs."""
    out = []
    for c in ["test_0139_w039", "test_0211_cropB"]:
        d = load_crop(c)
        rs = resamples_for(c)
        for k in ["L1_lift9_256_official", "B_stos_2x", "D_p4s2_tta4"]:
            p = d["p"][k]; m = d["eval"] & np.isfinite(p)
            idx = np.flatnonzero(m.ravel()); blocks = BID.ravel()[idx]
            y = d["y"].ravel()[idx]; s = p.ravel()[idx].astype(np.float64)
            y_s, b_s, starts = prep(y, s, blocks)
            order_by_block = [np.flatnonzero(blocks == b) for b in range(NBLK)]
            for r in range(5):
                sel = np.concatenate([order_by_block[b] for b in rs[r]])
                a_sk = roc_auc_score(y[sel], s[sel]); p_sk = average_precision_score(y[sel], s[sel])
                bw = np.bincount(rs[r], minlength=NBLK).astype(np.float64)
                a_w, p_w = weighted_auc_ap(y_s, b_s, starts, bw[b_s])
                # also sklearn with sample_weight
                a_sw = roc_auc_score(y, s, sample_weight=bw[blocks]); p_sw = average_precision_score(y, s, sample_weight=bw[blocks])
                out.append(dict(crop=c, config=k, rep=r, auc_sklearn=a_sk, auc_weighted=a_w, ap_sklearn=p_sk, ap_weighted=p_w,
                                auc_absdiff=abs(a_sk - a_w), ap_absdiff=abs(p_sk - p_w),
                                auc_absdiff_sw=abs(a_sw - a_w), ap_absdiff_sw=abs(p_sw - p_w)))
    return out

def gpu_cpu_checks():
    res = []
    E = EXP
    pairs = [
      ("GPU L1 w039 vs CPU L1 w039", GPU/"test_0139_w039_gpu_check_L1_w039_d0.npy", HERE/"preds/test_0139_w039_L1_lift9_256_official_d0.npy", "test_0139_w039"),
      ("GPU full-run L1 w039 vs CPU L1 w039", GPU/"test_0139_w039_L1_lift9_256_official_d0.npy", HERE/"preds/test_0139_w039_L1_lift9_256_official_d0.npy", "test_0139_w039"),
      ("GPU stos1x 0211B vs saved phase3", GPU/"test_0211_cropB_gpu_check_stos1x_0211B_d0.npy", E/"phase3/preds/test_0211_cropB_zeroshot_1x_d0.npy", "test_0211_cropB"),
      ("GPU stos1x 0211B vs CPU sanity", GPU/"test_0211_cropB_gpu_check_stos1x_0211B_d0.npy", HERE/"preds/test_0211_cropB_sanity_stos1x_p4sigma_d0.npy", "test_0211_cropB"),
      ("CPU sanity stos1x 0211B vs saved phase3", HERE/"preds/test_0211_cropB_sanity_stos1x_p4sigma_d0.npy", E/"phase3/preds/test_0211_cropB_zeroshot_1x_d0.npy", "test_0211_cropB"),
      ("GPU stos2x w039 vs saved phase3", GPU/"test_0139_w039_gpu_check_stos2x_w039_d0.npy", E/"phase3/preds/test_0139_w039_zeroshot_2x_d0.npy", "test_0139_w039"),
      ("GPU stos2x w039 vs CPU sanity", GPU/"test_0139_w039_gpu_check_stos2x_w039_d0.npy", HERE/"preds/test_0139_w039_sanity_stos2x_p4sigma_d0.npy", "test_0139_w039"),
      ("CPU sanity stos2x w039 vs saved phase3", HERE/"preds/test_0139_w039_sanity_stos2x_p4sigma_d0.npy", E/"phase3/preds/test_0139_w039_zeroshot_2x_d0.npy", "test_0139_w039"),
    ]
    for c in IDS:
        pairs.append((f"GPU L2 vs CPU L2", GPU/f"{c}_L2_lift9_128_matched_d0.npy", HERE/f"preds/{c}_L2_lift9_128_matched_d0.npy", c))
    for c in ["va_0139_w035_0", "va_0139_w035_1"]:
        pairs.append((f"GPU L1 vs CPU L1", GPU/f"{c}_L1_lift9_256_official_d0.npy", HERE/f"preds/{c}_L1_lift9_256_official_d0.npy", c))
    pairs.append(("GPU L3 vs CPU L3", GPU/"test_0139_w039_L3_lift9_128_matched_tta4_d0.npy", HERE/"preds/test_0139_w039_L3_lift9_128_matched_tta4_d0.npy", "test_0139_w039"))
    for label, fa, fb, c in pairs:
        if not (Path(fa).exists() and Path(fb).exists()):
            res.append(dict(check=label, crop=c, missing=True)); continue
        a = np.load(fa); b = np.load(fb)
        z = np.load(HERE/"data"/f"crop_{c}.npz"); ev = z["eval_mask"]
        fa_ = np.isfinite(a) & ev; fb_ = np.isfinite(b) & ev; mm = fa_ & fb_
        y = z["ref_bin"][mm].astype(int)
        res.append(dict(check=label, crop=c, nan_mismatch=int((fa_ != fb_).sum()),
                        max_abs=float(np.max(np.abs(a[mm]-b[mm]))), mean_abs=float(np.mean(np.abs(a[mm]-b[mm]))),
                        spearman=float(spearmanr(a[mm], b[mm]).statistic),
                        auc_a=float(roc_auc_score(y, a[mm])), auc_b=float(roc_auc_score(y, b[mm])),
                        ap_a=float(average_precision_score(y, a[mm])), ap_b=float(average_precision_score(y, b[mm]))))
    return res

def main():
    t0 = time.time()
    missing = [(k, c) for k, f in CFG.items() for c in IDS if not Path(f(c)).exists()]
    data = {c: load_crop(c) for c in IDS}
    scores = {}
    for k in CFG:
        scores[k] = {}
        for c in IDS:
            if k not in data[c]["p"]: continue
            p = data[c]["p"][k]; m = data[c]["eval"] & np.isfinite(p)
            y = data[c]["y"][m]
            scores[k][c] = dict(auc=float(roc_auc_score(y, p[m])), ap=float(average_precision_score(y, p[m])), n=int(m.sum()), n_eval=int(data[c]["eval"].sum()))
    def means(k):
        return {g: {met: float(np.mean([scores[k][c][met] for c in cs])) for met in ("auc","ap")} for g, cs in GROUPS.items() if all(c in scores[k] for c in cs)}
    means_all = {k: means(k) for k in CFG if scores[k]}

    # orientation check
    orient = {}
    for c in IDS:
        d = data[c]; row = {}
        A = d["p"].get("A_stos_native")
        for k in ["L1_lift9_256_official","L2_lift9_128_matched","L3_lift9_128_matched_tta4","L4_lift9_128_matched_2x","S1_stos_256_official","B_stos_2x","C_p4s2"]:
            if k not in d["p"] or A is None: continue
            p = d["p"][k]; m = d["eval"] & np.isfinite(p) & np.isfinite(A)
            row[k] = dict(spearman_vs_stos_native=float(spearmanr(p[m], A[m]).statistic),
                          spearman_vs_ref_cont=float(spearmanr(p[m], d["ref_cont"][m]).statistic),
                          pred_mean=float(p[m].mean()), pred_p05=float(np.percentile(p[m],5)), pred_p95=float(np.percentile(p[m],95)),
                          auc=scores[k][c]["auc"], auc_flipped=float(roc_auc_score(d["y"][m], -p[m])))
        orient[c] = row
    checks = gpu_cpu_checks()

    ks = [k for k in CFG if scores[k]]
    lines = []
    lines.append("== per-crop AUC / AP ==")
    lines.append("crop".ljust(18) + "".join(k[:14].rjust(15) for k in ks))
    for c in IDS:
        lines.append(c.ljust(18) + "".join((f"{scores[k][c]['auc']:.4f}/{scores[k][c]['ap']:.4f}" if c in scores[k] else "-").rjust(15) for k in ks))
    for g in GROUPS:
        lines.append(("mean "+g).ljust(18) + "".join((f"{means_all[k][g]['auc']:.4f}/{means_all[k][g]['ap']:.4f}" if g in means_all[k] else "-").rjust(15) for k in ks))
    lines.append("== GPU vs CPU / saved checks ==")
    for r in checks:
        if r.get("missing"): lines.append(f"{r['check']} {r['crop']}: MISSING"); continue
        lines.append(f"{r['check']} | {r['crop']}: spearman {r['spearman']:.6f} meanabs {r['mean_abs']:.5f} maxabs {r['max_abs']:.5f} nan_mismatch {r['nan_mismatch']} AUC {r['auc_a']:.4f}/{r['auc_b']:.4f} AP {r['ap_a']:.4f}/{r['ap_b']:.4f}")
    lines.append("== orientation check (Spearman vs stos native | vs ref_cont | AUC | AUC flipped) ==")
    for c in IDS:
        for k, v in orient[c].items():
            lines.append(f"{c} {k}: {v['spearman_vs_stos_native']:.4f} | {v['spearman_vs_ref_cont']:.4f} | {v['auc']:.4f} | {v['auc_flipped']:.4f} | mean {v['pred_mean']:.4f}")
    if missing: lines.append(f"MISSING: {missing}")
    print("\n".join(lines), flush=True)
    json.dump(dict(source=LIFT_SRC, scores=scores, means=means_all, orientation_check=orient, gpu_cpu_checks=checks, missing=[list(x) for x in missing]),
              open(HERE/"results_gpu_points.json", "w"), indent=1)
    (HERE/"results_gpu_points.txt").write_text("\n".join(lines) + "\n")

    # verify fast bootstrap
    chk = check_against_sklearn()
    max_da = max(x["auc_absdiff"] for x in chk); max_dp = max(x["ap_absdiff"] for x in chk)
    print(f"== fast bootstrap check vs sklearn: {len(chk)} cases, max |dAUC| {max_da:.2e}, max |dAP| {max_dp:.2e}; "
          f"vs sklearn sample_weight max |dAUC| {max(x['auc_absdiff_sw'] for x in chk):.2e}, max |dAP| {max(x['ap_absdiff_sw'] for x in chk):.2e}", flush=True)
    json.dump(chk, open(HERE/"bootstrap_fast_check.json", "w"), indent=1)
    if max_da > 1e-6 or max_dp > 1e-6:
        print("FAST BOOTSTRAP MISMATCH - aborting", flush=True); sys.exit(2)

    # bootstrap in parallel over (crop, config)
    jobs = [(c, k) for c in IDS for k in ks]
    boot = {}
    with Pool(NPROC) as pool:
        for i, (c, k, aucs, aps) in enumerate(pool.imap_unordered(boot_crop_config, jobs)):
            boot[(c, k)] = {"auc": aucs, "ap": aps}
            print(f"boot done {i+1}/{len(jobs)} {c} {k} ({time.time()-t0:.0f}s)", flush=True)
    np.savez(HERE/"bootstrap_reps.npz", **{f"{c}|{k}|{met}": boot[(c, k)][met] for (c, k) in boot for met in ("auc","ap")})

    COMPS = []
    for L in ["L1_lift9_256_official", "L2_lift9_128_matched", "L3_lift9_128_matched_tta4", "L4_lift9_128_matched_2x"]:
        for O in ["A_stos_native", "B_stos_2x", "C_p4s2", "D_p4s2_tta4"]:
            COMPS.append((O, L))   # diff = ours - lift9 (positive => ours higher)
    COMPS += [("L4_lift9_128_matched_2x", "L2_lift9_128_matched"),
              ("L4_lift9_128_matched_2x", "L1_lift9_256_official"),
              ("B_stos_2x", "A_stos_native"),
              ("S1_stos_256_official", "A_stos_native"),
              ("L1_lift9_256_official", "S1_stos_256_official"),
              ("L2_lift9_128_matched", "L1_lift9_256_official"),
              ("L3_lift9_128_matched_tta4", "L2_lift9_128_matched"),
              ("D_p4s2_tta4", "B_stos_2x"),
              ("C_p4s2", "B_stos_2x")]
    diffs = {}
    for a, b in COMPS:
        key = f"{a} - {b}"
        diffs[key] = {}
        for metric in ("auc", "ap"):
            per_crop = {c: scores[a][c][metric] - scores[b][c][metric] for c in IDS}
            bb = {c: boot[(c, a)][metric] - boot[(c, b)][metric] for c in IDS}
            res = {"per_crop": {}}
            for c in IDS:
                bs = bb[c][np.isfinite(bb[c])]
                res["per_crop"][c] = dict(diff=per_crop[c], lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
            for g, cs in GROUPS.items():
                bs = np.mean([bb[c] for c in cs], axis=0); bs = bs[np.isfinite(bs)]
                res[g] = dict(diff=float(np.mean([per_crop[c] for c in cs])), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
            diffs[key][metric] = res
    json.dump(dict(source=LIFT_SRC, scores=scores, means=means_all, diffs=diffs, orientation_check=orient, gpu_cpu_checks=checks,
                   bootstrap=dict(blocks="64x64 (8x8 per crop)", reps=NB, seed=0, ci="percentile 95%")),
              open(HERE/"results_gpu.json", "w"), indent=1)
    lines = []
    for metric in ("auc", "ap"):
        lines.append(f"== paired diffs ({metric.upper()}), diff = first - second, 95% block-bootstrap CI ==")
        for key, v in diffs.items():
            s = key.ljust(50)
            for g in GROUPS:
                x = v[metric][g]; s += f" | {g}: {x['diff']:+.4f} [{x['lo']:+.4f},{x['hi']:+.4f}]"
            lines.append(s)
        lines.append(f"-- per crop ({metric.upper()}) --")
        for key, v in diffs.items():
            s = key.ljust(50)
            for c in IDS:
                x = v[metric]["per_crop"][c]; s += f" | {c}: {x['diff']:+.4f} [{x['lo']:+.4f},{x['hi']:+.4f}]"
            lines.append(s)
    print("\n".join(lines), flush=True)
    (HERE/"results_gpu_tables.txt").write_text("\n".join(lines) + "\n")
    print(f"ALL DONE ({time.time()-t0:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
