# Phase 2 — Distilling reader-v3 into stos at 9 µm (native 3D ink)

Date: 2026-12-20 (ART).

## 1. Split and eligibility receipt

Checked with `ink3d-check --strict`: **15/15 regions `clear`**, 0 overlap, 0 unknown. Profile `ink_9um@reader-v3`: **`clear`** (reader-v3 is named as allowed on the prize page). Receipt: `receipts/ink3d_check_receipt_p2.json`. The reserved start is floor(2Z/3) of the listed volume, which is our conservative reading; the organisers' boundary is authoritative.

| Split | Crops | Scrolls / segments | Check |
|---|---|---|---|
| Train (10) | 3× PHerc1447 w058, 2× PHerc1447 w060, PHerc0800 s0, PHerc0800 s1, 3× PHerc0841 w00 | z 11331–14332 on 20250521151220 (reserved starts at z ≥ 16198); PHerc0800 z 11587–12141; PHerc0841 is not a GP scroll | clear |
| Val (2) | PHerc1447 w062 ×2 | z 11833–12728 | clear |
| Held-out test (3) | PHerc0211 cropA (same crop as Phase 1), PHerc0211 cropB, PHerc0139 w039 (human labels, same as Phase 1) | PHerc0211 z 7890–9000 (reserved starts at z ≥ 12944); PHerc0139 is not a GP scroll | clear |

Note on "strict held-out": the validation set is PHerc1447 w062, a different segment of the same scroll that supplies 5 of the 10 training crops. PHerc0211 and PHerc0139 were never used for training or model selection. The best variant was picked on validation only.

Targets: pseudo-labels from reader-v3 (2.5D) rendered on the same surfaces. For the PHerc0139 test, the metrics are computed against the human ink labels.

## 2. Results (surface d0; ROC-AUC / AP / best Dice / Pearson r)

### Held-out PHerc0211 cropA
| Model | AUC | AP | Dice | r |
|---|---|---|---|---|
| Zero-shot stos 1× | 0.611 | 0.178 | 0.268 | 0.137 |
| Zero-shot stos 2× | 0.546 | 0.153 | 0.231 | 0.130 |
| Run 1 dec_zscore (best by val) | 0.595 | 0.158 | 0.252 | 0.195 |
| Run 1 dec_zscore + TTA-4 | 0.575 | 0.156 | 0.237 | 0.162 |
| Run 1 full_zscore | 0.626 | 0.174 | 0.280 | 0.214 |
| Run 2 cal_1x_dec_raw | 0.600 | 0.170 | 0.252 | 0.174 |
| Run 2 cal_1x_full_raw | 0.611 | 0.184 | 0.264 | 0.184 |
| Run 2 cal_2x_full_raw (best by val) | 0.563 | 0.166 | 0.241 | 0.129 |
| Run 2 cal_2x_full_raw + TTA-4 | 0.574 | 0.180 | 0.244 | 0.139 |

### Held-out PHerc0211 cropB
| Model | AUC | AP | Dice | r |
|---|---|---|---|---|
| Zero-shot stos 1× | 0.688 | 0.316 | 0.299 | 0.339 |
| Zero-shot stos 2× | 0.688 | 0.313 | 0.326 | 0.304 |
| Run 1 dec_zscore (best by val) | 0.738 | 0.266 | 0.357 | 0.341 |
| Run 1 dec_zscore + TTA-4 | **0.786** | 0.303 | 0.376 | 0.412 |
| Run 2 cal_1x_dec_raw | 0.722 | 0.227 | 0.329 | 0.305 |
| Run 2 cal_1x_full_raw | 0.646 | 0.179 | 0.276 | 0.244 |
| Run 2 cal_2x_full_raw (best by val) | 0.766 | **0.455** | **0.469** | 0.385 |
| Run 2 cal_2x_full_raw + TTA-4 | 0.785 | **0.479** | **0.473** | 0.420 |

### Held-out PHerc0139 w039 (human labels)
| Model | AUC | AP | Dice |
|---|---|---|---|
| Zero-shot stos 1× | 0.499 | 0.392 | 0.396 |
| Zero-shot stos 2× | **0.679** | **0.563** | **0.544** |
| Run 1 dec_zscore | 0.550 | 0.381 | 0.451 |
| Run 1 dec_zscore + TTA-4 | 0.553 | 0.395 | 0.457 |
| Run 2 cal_1x_dec_raw | 0.551 | 0.409 | 0.448 |
| Run 2 cal_1x_full_raw | 0.542 | 0.439 | 0.439 |
| Run 2 cal_2x_full_raw | 0.662 | 0.528 | 0.522 |
| Run 2 cal_2x_full_raw + TTA-4 | 0.648 | 0.520 | 0.510 |

Pearson r is undefined (nan) on PHerc0139 because the reference is a binary label.

### Validation PHerc1447 w062 (mean of the 2 crops, AUC)
Zero-shot 1× 0.665 · zero-shot 2× 0.623 · Run 1 dec_zscore ~0.62 · Run 2 cal_1x_dec_raw 0.642 · cal_1x_full_raw 0.652 · **cal_2x_full_raw 0.736**.

### Reading the numbers honestly
- **cropB improves, cropA does not.** On cropB, distillation lifts AUC from 0.688 to 0.785–0.786 (both runs), and Run 2 raises AP from 0.316 to 0.479 and Dice from 0.299 to 0.473. On cropA, every distilled model is at or below zero-shot (0.563–0.626 vs 0.611), and the variant chosen on validation (cal_2x) is the worst one there (0.563).
- **On PHerc0139, distillation does not beat a plain 2× upsample.** Zero-shot at 2× already reaches AUC 0.679 / AP 0.563, and cal_2x gets 0.662 / 0.528.
- **Calibrating the targets helped AP and Dice on cropB, but not everywhere.** It did not fix cropA, and the 1× calibrated variants are no better than Run 1.
- **±1-normal max** changes AUC by less than ±0.01 in Phase 2 (the Phase 1 gain of +0.008–0.015 does not show up here).

## 3. Key scientific takeaways
1. **Global CDF-matching to 2.4 µm collapses on unseen Grand Prize scrolls** (Phase 1): on PHerc0211 and PHerc1447, pred_mean ≈ 0.006 and AUC ≈ 0.49–0.51, worse than raw upsampling. It only helps on in-domain PHerc0139.
2. **The reader-v3 TIF background floor is about 68/255, not 0**, which blurs the pseudo-label strokes. Run 2 recalibrated the targets (floor → 0, ink ≥ 185/255 → 1, confidence weights) and switched to weighted BCE. The result: sharper contrast and better AP/Dice on cropB, but no general AUC gain.
3. **Normal-tube ±1 supervision / evaluation:** a small effect, not decisive at this scale.
4. **1× vs 2× upsampling:** training at 2× (~4.5 µm) is the only variant that clearly improves validation (0.736 vs ~0.64–0.66) and helps cropB and PHerc0139. It hurts cropA. The effect is scroll- and region-dependent.
5. **Bottom line:** distilling reader-v3 into stos at 9 µm gives a real but inconsistent gain. It depends heavily on the region, and it does not produce readable letters.

## 4. Visual assessment


- PHerc0139: the human labels show clear **ΚΑ** strokes. Zero-shot shows fragments that line up with parts of the letters. The distilled cal_2x output is a diffuse, blotchy field: broad bright areas follow where the strokes are, but the letter shapes are **not readable**.
- PHerc0211 cropA/cropB and val 1447: the reader-v3 references show smooth blobs (not letters). The distilled outputs are noisy and speckled, without clean strokes.
- **No letter is readable in any distilled output.**

## 5. GPU cost

| Run | GPU | Uptime | Cost |
|---|---|---|---|
| Phase 2 Run 1 | A40 @ USD 0.59/hr | 1375 s | USD 0.1852 |
| Phase 2 Run 2 | A40 @ USD 0.59/hr | 1569 s | USD 0.2246 |
| **Phase 2 total** | | | **USD 0.4098** |

See `results/runpod_billing_summary.json` for all phases.
