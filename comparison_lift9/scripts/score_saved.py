#!/usr/bin/env python3
"""Score saved phase-3/4 predictions on the rebuilt crops; confirm they match metrics_p3/p4."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
HERE = Path(__file__).resolve().parent.parent
EXP = HERE.parent / "ink3d_exp"
IDS = ["test_0139_w039","va_0139_w035_0","va_0139_w035_1","test_0211_cropA","test_0211_cropB","va_0800_s0_0","va_0800_s1_0","va_0800_s2_0"]
SRC = {
 "A_stos_native": (EXP/"phase3"/"preds", "zeroshot_1x", "metrics_p3"),
 "B_stos_2x": (EXP/"phase3"/"preds", "zeroshot_2x", "metrics_p3"),
 "C_p4s2": (EXP/"phase4"/"preds", "p4_stage2_human_sharpen", "metrics_p4"),
 "D_p4s2_tta4": (EXP/"phase4"/"preds", "p4_stage2_human_sharpen_tta4", "metrics_p4"),
}
M = {"metrics_p3": json.load(open(EXP/"phase3"/"metrics_p3.json"))["eval_d0"], "metrics_p4": json.load(open(EXP/"phase4"/"metrics_p4.json"))["eval_d0"]}
out = {}
for tag,(d,name,mk) in SRC.items():
    out[tag] = {}
    for cid in IDS:
        z = np.load(HERE/"data"/f"crop_{cid}.npz")
        p = np.load(d/f"{cid}_{name}_d0.npy")
        m = z["eval_mask"] & np.isfinite(p)
        y = z["ref_bin"][m].astype(int)
        auc = roc_auc_score(y, p[m]); ap = average_precision_score(y, p[m])
        ref = M[mk][name][cid]
        out[tag][cid] = dict(auc=auc, ap=ap, reported_auc=ref["roc_auc"], reported_ap=ref["ap"], n=int(m.sum()), n_eval=int(z["eval_mask"].sum()))
        print(tag, cid, f"{auc:.4f}/{ap:.4f}", "reported", ref["roc_auc"], ref["ap"], "n", int(m.sum()), int(z["eval_mask"].sum()))
json.dump(out, open(HERE/"saved_scores_check.json","w"), indent=1)
