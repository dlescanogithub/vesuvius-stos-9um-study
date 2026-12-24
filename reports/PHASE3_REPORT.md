# Phase 3: hybrid 9 µm 3D ink distillation (2-teacher consensus + human labels, 2× upsample)

Date: 2026-12-20, ~13:28 ART.

## 1. The 40-crop split and the eligibility receipt

`ink3d-check --strict` receipt: `receipts/ink3d_check_receipt_p3_p4.json`. **40/40 regions `clear`**, 0 "overlap (reserved region)", 0 "unknown". Model profiles: `ink_9um@reader-v3` **clear** and `ink_9um@argus-v3` **clear** (argus-v3 and reader-v3 both clear). The reserved start is floor(2Z/3) of the listed volume, which is our conservative reading; the organisers' boundary is authoritative.

| Split | # | Crops | Supervision | z / notes |
|---|---|---|---|---|
| Train | 32 | PHerc1447 w058 ×4, w060 ×3, w062 ×3 (10) | 2-teacher consensus (reader-v3 ∩ argus-v3, both > 155) | z 11292–14331 on 20250521151220; reserved starts at z ≥ 16198 |
| | | PHerc0841 w00 ×4, s1 ×3, s2 ×3 (10) | 2-teacher consensus | PHerc0841 is not a GP scroll |
| | | PHerc0139 w040 ×4, w041 ×4, w044 ×4 (12) | **real human ink labels** | PHerc0139 is not a GP scroll |
| Cross-scroll val (unseen) | 5 | PHerc0800 s0, s1, s2 (3) | 2-teacher consensus | z 11589–12506; reserved starts at z ≥ 16198. PHerc0800 was training data in Phase 2, but not in Phase 3 |
| | | PHerc0139 w035 ×2 | human labels | different segment from w039 and from the training segments |
| Strict held-out test | 3 | PHerc0211 cropA, PHerc0211 cropB | reader-v3 reference (binarised > 160/255, same as Phases 1–2) | z 7890–9001; reserved starts at z ≥ 12944 |
| | | PHerc0139 w039 | human labels (evaluated only inside the supervision mask) | same crop as Phases 1–2 |

PHerc0211 and PHerc0139 w039 were never used for training or model selection. The best variant was picked on the validation score alone: mean of the PHerc0800 and PHerc0139-w035 scores. It picked **p3_2x_hybrid_focal_dice** (val 0.5182, best step 2100) over p3_2x_hybrid_bce (0.5102, best step 2800).

Training: `stos` initialised from the public 9 µm checkpoint, input upsampled 2× (~4.5 µm), 2800 steps per variant. Two losses were tried: weighted BCE, and focal BCE + Dice.

## 2. Apples-to-apples results (surface d0; AUC / AP / best Dice)

All Phase 3 rows come from `phase3/metrics_p3.json` and share the same inference run and the same references. The Phase 2 rows come from the saved `phase2/preds/*.npy`, re-scored with the Phase 3 references and masks. They reproduce the Phase 2 report exactly for AUC and AP, so the references are identical across phases. This does not hold for the best Dice on w039 in the two Phase 2 rows below: best Dice depends on the threshold grid searched, and Phase 3 searches quantiles 0.45–0.99 (55 steps) while Phase 2 searched 0.50–0.99 (50 steps). One caveat: the zero-shot baseline is not bit-identical between the Phase 2 and Phase 3 runs. Spearman between the two zero-shot 1× maps is 0.78–0.87. The AUC moves by up to ±0.03 (cropA 0.611 → 0.596, cropB 0.688 → 0.712, w039 0.499 → 0.532). So differences below ~0.03 AUC are within run-to-run noise.

### Held-out PHerc0211 cropA (reader-v3 reference)
| Model | AUC | AP | Dice |
|---|---|---|---|
| Zero-shot stos 1× | **0.596** | 0.192 | 0.252 |
| Zero-shot stos 2× | 0.548 | 0.141 | 0.245 |
| Phase 2 best cal_2x_full_raw | 0.563 | 0.166 | 0.241 |
| Phase 2 best cal_2x_full_raw + TTA-4 | 0.574 | 0.180 | 0.244 |
| P3 hybrid BCE | 0.575 | 0.185 | 0.244 |
| P3 hybrid focal+Dice | 0.584 | 0.193 | 0.256 |
| P3 hybrid focal+Dice + TTA-4 | **0.600** | **0.213** | **0.273** |
| P3 ensemble (BCE+focal) + TTA-4 | 0.594 | 0.207 | 0.264 |

### Held-out PHerc0211 cropB (reader-v3 reference)
| Model | AUC | AP | Dice |
|---|---|---|---|
| Zero-shot stos 1× | 0.712 | 0.282 | 0.310 |
| Zero-shot stos 2× | 0.718 | 0.348 | 0.342 |
| Phase 2 best cal_2x_full_raw | 0.766 | 0.455 | 0.469 |
| Phase 2 best cal_2x_full_raw + TTA-4 | **0.785** | **0.479** | **0.473** |
| P3 hybrid BCE | 0.736 | 0.314 | 0.354 |
| P3 hybrid focal+Dice | 0.765 | 0.350 | 0.378 |
| P3 hybrid focal+Dice + TTA-4 | 0.776 | 0.368 | 0.374 |
| P3 ensemble (BCE+focal) + TTA-4 | 0.773 | 0.370 | 0.375 |

### Held-out PHerc0139 w039 (human labels)
| Model | AUC | AP | Dice |
|---|---|---|---|
| Zero-shot stos 1× | 0.532 | 0.410 | 0.452 |
| Zero-shot stos 2× | 0.677 | 0.578 | 0.545 |
| Phase 2 best cal_2x_full_raw | 0.662 | 0.528 | 0.531 (best over the 0.45–0.99 grid; 0.522 on the Phase 2 grid 0.50–0.99) |
| Phase 2 best cal_2x_full_raw + TTA-4 | 0.649 | 0.520 | 0.519 (best over the 0.45–0.99 grid; 0.510 on the Phase 2 grid 0.50–0.99) |
| **P3 hybrid BCE** | **0.708** | **0.585** | **0.559** |
| P3 hybrid BCE, ±1-normal max | **0.719** | **0.592** | **0.572** |
| P3 hybrid focal+Dice | 0.700 | 0.574 | 0.557 |
| P3 hybrid focal+Dice + TTA-4 (the variant picked by val) | 0.680 | 0.555 | 0.544 |
| P3 ensemble (BCE+focal) + TTA-4 | 0.691 | 0.567 | 0.551 |

### Unseen cross-scroll validation (mean over crops, d0)
| Model | PHerc0800 (3 crops) AUC / AP / Dice | PHerc0139 w035 (2 crops, human) AUC / AP / Dice |
|---|---|---|
| Zero-shot 1× | 0.501 / 0.133 / 0.227 | 0.460 / 0.307 / 0.358 |
| Zero-shot 2× | 0.666 / 0.270 / 0.336 | 0.554 / 0.365 / 0.435 |
| P3 hybrid BCE | 0.734 / 0.296 / 0.380 | 0.592 / 0.420 / 0.462 |
| P3 hybrid focal+Dice | 0.754 / 0.334 / 0.398 | 0.579 / 0.406 / 0.452 |
| P3 hybrid focal+Dice + TTA-4 | **0.767** / 0.336 / 0.401 | 0.586 / 0.412 / 0.457 |
| P3 ensemble + TTA-4 | 0.758 / 0.318 / 0.394 | **0.596** / **0.423** / **0.463** |

### ±1-normal max
Using the max over the normal tube changes AUC by about ±0.01 in most places. The one exception is w039 BCE, which goes from 0.708 to 0.719.

### Reading the numbers honestly
- **PHerc0139 w039 (human labels): the first time distillation beats the plain 2× upsample.** BCE gets AUC 0.708 vs 0.677 for zero-shot 2× and 0.662 for Phase 2. The gain in AP is small (0.585 vs 0.578), and so is the gain in Dice (0.559 vs 0.545). The variant picked on validation (focal+Dice + TTA) only ties zero-shot 2× (0.680 vs 0.677). So the improvement depends on which variant you pick, and it was not the one chosen in advance.
- **PHerc0211 cropB:** Phase 3 beats zero-shot (0.776 vs 0.712–0.718 AUC), but it **does not beat Phase 2**. Phase 2 cal_2x + TTA is clearly better on AP (0.479 vs 0.368) and Dice (0.473 vs 0.374).
- **PHerc0211 cropA:** still no real improvement. The best Phase 3 result, 0.600, is at the level of zero-shot 1× (0.596, and 0.611 in Phase 2).
- **Unseen validation:** clear gains over zero-shot 2× on PHerc0800 (+0.09 AUC) and on w035 (+0.03–0.04 AUC). These are the crops used to choose the model, so they are weaker evidence than the held-out crops.

## 3. Visual assessment (side-by-side figures, not included in this repository)
- **No letter is readable in any Phase 3 output.** The hybrid training raised ranking metrics (AUC) but made the maps visually *less* sharp, not more.

## 4. GPU cost

| Item | GPU | Wall | Cost |
|---|---|---|---|
| Phase 3 hybrid run | A40 @ USD 0.59/hr | 2978.8 s (~49.6 min) | USD 0.4819 at teardown; **USD 0.5164** after delayed billing settled |

See `results/runpod_billing_summary.json` for all phases.
