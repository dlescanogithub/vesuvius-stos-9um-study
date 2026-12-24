# Comparison with Lift9 (v8b) on eight 9 µm crops

This folder compares the models from this repository with **Lift9**, independent public work by andreBurnt on the same problem: adapting 3D ink detection to ~9 µm scans ([github.com/andreBurnt/stos-9um-3d-ink](https://github.com/andreBurnt/stos-9um-3d-ink), MIT licence). We ran Lift9's released v8b model ourselves, with its published recipe. **The Lift9 author has not reviewed or checked this comparison.** Lift9 publishes its own evaluation on PHerc0841 and PHerc1447, with a different protocol, so these numbers are not meant to replace theirs.

Date of the runs: 2026-12-23. The configurations and the primary comparison were written down in [PLAN.md](PLAN.md) before any Lift9 score was computed.

## Summary

- With its published recipe (L1: 256³ windows, Gaussian sigma = side/8, tile validity, no TTA), Lift9 scores below zero-shot `stos` with 2x upsampling (B) and below our fine-tuned model (C, D) on the mean of the eight crops.
- The only comparison that Lift9 wins is against zero-shot `stos` at native 9 µm (A): on the eight crops, L1 is ahead of A by 0.0305 AUC (95% CI 0.0014 to 0.0591).
- On the two PHerc0211 crops, the only ones held out for both sides, our fine-tuned model with TTA (D) is ahead of L1 by +0.0834 AUC (95% CI +0.0209 to +0.1502). Zero-shot `stos` 2x (B) is ahead there by +0.0272, with a CI that includes 0.
- 2x upsampling also raises Lift9's AP (L4 − L2: +0.0730 AP, CI +0.0302 to +0.1125), while its AUC change is within noise (+0.0284, CI −0.0026 to +0.0584). L4 is a diagnostic, not Lift9's recipe.
- These are eight small crops. Treat the results as indicative, not definitive.

## Fairness caveats

- **Only PHerc0211 cropA and cropB are held out for both models.** Their reference comes from `reader-v3`, which is also one of the teachers of our fine-tuned model. This favours our model.
- **The PHerc0139 crops favour Lift9:** PHerc0139 is one of Lift9's training scrolls. In addition, PHerc0139 w035 was part of the validation set used to select our model.
- **The PHerc0800 crops helped select our model** (validation set), which favours our model.
- No recipe was chosen by score. The primary comparison is L1 (Lift9's published recipe) against A, B, C and D. L2, L3, L4 and S1 are secondary.
- The window geometry and surface sampling come from our Phase 4 code, not from Lift9's evaluator. Lift9 has not published predictions on these crops, so a bit-level comparison with its evaluator was not possible.

## Configurations

| Key | Model and protocol |
|---|---|
| A | original public `stos`, native 9 µm, 128³ windows, step 64, sigma = side/4, voxel validity |
| B | original public `stos`, 2x trilinear upsampling, same protocol as A, no training |
| C | our fine-tuned model (Phase 4 Stage 2), no TTA |
| D | our fine-tuned model (Phase 4 Stage 2), 4-view flip TTA |
| L1 | Lift9 v8b, published recipe: native 9 µm, 256³ windows, step 128, sigma = side/8, tile validity, no TTA |
| L2 | Lift9 v8b, protocol matched to ours: 128³, step 64, sigma = side/4, voxel validity, no TTA |
| L3 | L2 + the same 4-view flip TTA as our model (Lift9's published TTA setting is `none`) |
| L4 | L2 + 2x trilinear upsampling per window (diagnostic only; Lift9 does not upsample internally) |
| S1 | original `stos`, native 9 µm, run with the L1 protocol (256³, sigma = side/8, tile validity) |

A–D are the predictions saved by the Phase 3 and Phase 4 runs of this study (GPU, bf16). Lift9 and S1 were run on a GPU with bf16 autocast.

## AUC / AP per crop (surface d=0, inside the evaluation mask)

| Crop | A stos 1x | B stos 2x | C ours, no TTA | D ours + TTA-4 | L1 Lift9 published | L2 Lift9 matched | L3 = L2 + TTA-4 | L4 = L2 + 2x | S1 stos, L1 protocol |
|---|---|---|---|---|---|---|---|---|---|
| PHerc0139 w039 (human labels) | 0.5322 / 0.4100 | 0.6768 / 0.5776 | 0.7085 / 0.5808 | 0.7020 / 0.5795 | 0.5677 / 0.4365 | 0.5975 / 0.4521 | 0.5837 / 0.4406 | 0.6430 / 0.5650 | 0.4748 / 0.3399 |
| PHerc0139 w035 crop 0 (human labels) | 0.4044 / 0.2319 | 0.5757 / 0.3095 | 0.5890 / 0.3145 | 0.5991 / 0.3222 | 0.4688 / 0.2408 | 0.5305 / 0.2812 | 0.5371 / 0.2803 | 0.6326 / 0.4045 | 0.4290 / 0.2346 |
| PHerc0139 w035 crop 1 (human labels) | 0.5151 / 0.3810 | 0.5329 / 0.4198 | 0.5351 / 0.4655 | 0.5800 / 0.5127 | 0.5538 / 0.4190 | 0.5656 / 0.4601 | 0.5766 / 0.4814 | 0.5715 / 0.4521 | 0.4217 / 0.3158 |
| PHerc0211 cropA (reader-v3 reference) | 0.5964 / 0.1920 | 0.5484 / 0.1412 | 0.5645 / 0.1685 | 0.5806 / 0.1812 | 0.4972 / 0.1311 | 0.5289 / 0.1644 | 0.4998 / 0.1377 | 0.5011 / 0.1245 | 0.6552 / 0.2102 |
| PHerc0211 cropB (reader-v3 reference) | 0.7122 / 0.2821 | 0.7184 / 0.3477 | 0.7772 / 0.4184 | 0.7985 / 0.4294 | 0.7152 / 0.2821 | 0.7336 / 0.2565 | 0.6851 / 0.2151 | 0.7441 / 0.3946 | 0.6729 / 0.1669 |
| PHerc0800 s0 (2-teacher consensus) | 0.4856 / 0.1334 | 0.6261 / 0.2299 | 0.7810 / 0.3679 | 0.8005 / 0.3811 | 0.6002 / 0.1764 | 0.5936 / 0.1778 | 0.5937 / 0.1724 | 0.5375 / 0.1620 | 0.5412 / 0.1695 |
| PHerc0800 s1 (2-teacher consensus) | 0.5814 / 0.2112 | 0.6895 / 0.4060 | 0.7217 / 0.4195 | 0.7346 / 0.4233 | 0.6125 / 0.2529 | 0.6161 / 0.2448 | 0.6103 / 0.2540 | 0.6553 / 0.4157 | 0.5264 / 0.1925 |
| PHerc0800 s2 (2-teacher consensus) | 0.4372 / 0.0551 | 0.6824 / 0.1754 | 0.7279 / 0.1710 | 0.7271 / 0.1655 | 0.4934 / 0.0708 | 0.5272 / 0.0744 | 0.5926 / 0.1126 | 0.6352 / 0.1768 | 0.5054 / 0.0650 |
| **Mean, 8 crops** | 0.5331 / 0.2371 | 0.6313 / 0.3259 | 0.6756 / 0.3633 | 0.6903 / 0.3744 | 0.5636 / 0.2512 | 0.5866 / 0.2639 | 0.5849 / 0.2618 | 0.6150 / 0.3369 | 0.5283 / 0.2118 |
| **Mean, PHerc0211 A/B** | 0.6543 / 0.2371 | 0.6334 / 0.2444 | 0.6709 / 0.2935 | 0.6895 / 0.3053 | 0.6062 / 0.2066 | 0.6312 / 0.2105 | 0.5924 / 0.1764 | 0.6226 / 0.2596 | 0.6640 / 0.1885 |
| **Mean, PHerc0800 (3)** | 0.5014 / 0.1332 | 0.6660 / 0.2704 | 0.7435 / 0.3195 | 0.7541 / 0.3233 | 0.5687 / 0.1667 | 0.5790 / 0.1657 | 0.5989 / 0.1797 | 0.6093 / 0.2515 | 0.5243 / 0.1423 |
| **Mean, PHerc0139 (3)** | 0.4839 / 0.3410 | 0.5951 / 0.4357 | 0.6109 / 0.4536 | 0.6270 / 0.4715 | 0.5301 / 0.3654 | 0.5645 / 0.3978 | 0.5658 / 0.4008 | 0.6157 / 0.4739 | 0.4418 / 0.2968 |

L1 and S1 (tile validity, 256³ windows) score a few more pixels than the other configurations (for example 169,131 vs 168,708 on w039). Each configuration is scored on its own finite pixels inside the evaluation mask, as in Phases 3–5.

## Paired differences against L1 (first − L1)

Spatial block bootstrap: 64×64 surface blocks (8×8 per crop), blocks resampled within each crop, 2,000 replicates, seed 0, percentile 95% CI. For means over several crops, each crop is resampled separately and the differences are averaged. "Within noise" means the CI includes 0.

| Comparison | Metric | 8 crops | PHerc0211 A/B (held out for both) | PHerc0800 | PHerc0139 |
|---|---|---|---|---|---|
| A − L1 | AUC | −0.0305 [−0.0591, −0.0014] | +0.0481 [−0.0112, +0.1109] | −0.0673 [−0.1258, −0.0074] | −0.0462 [−0.0872, −0.0020] |
| A − L1 | AP | −0.0141 [−0.0350, +0.0105] | +0.0305 [−0.0313, +0.1161] | −0.0335 [−0.0568, −0.0147] | −0.0245 [−0.0628, +0.0186] |
| B − L1 | AUC | +0.0677 [+0.0324, +0.1017] | +0.0272 [−0.0303, +0.0852] | +0.0973 [+0.0282, +0.1543] | +0.0650 [+0.0195, +0.1139] |
| B − L1 | AP | +0.0747 [+0.0348, +0.1097] | +0.0378 [−0.0279, +0.1055] | +0.1037 [+0.0380, +0.1638] | +0.0702 [+0.0238, +0.1164] |
| C − L1 | AUC | +0.1120 [+0.0795, +0.1447] | +0.0647 [+0.0008, +0.1336] | +0.1748 [+0.1138, +0.2264] | +0.0807 [+0.0294, +0.1326] |
| C − L1 | AP | +0.1120 [+0.0700, +0.1532] | +0.0868 [+0.0166, +0.1571] | +0.1527 [+0.0825, +0.2244] | +0.0881 [+0.0320, +0.1394] |
| D − L1 | AUC | +0.1267 [+0.0942, +0.1579] | +0.0834 [+0.0209, +0.1502] | +0.1853 [+0.1243, +0.2371] | +0.0969 [+0.0442, +0.1468] |
| D − L1 | AP | +0.1231 [+0.0789, +0.1639] | +0.0987 [+0.0241, +0.1743] | +0.1566 [+0.0846, +0.2272] | +0.1060 [+0.0481, +0.1574] |

Per crop, AUC, D − L1: w039 +0.1342 [+0.0459, +0.2157]; w035 crop 0 +0.1303 [+0.0608, +0.2003]; w035 crop 1 +0.0262 [−0.0707, +0.1259]; PHerc0211 cropA +0.0834 [−0.0095, +0.1836]; cropB +0.0833 [−0.0027, +0.1789]; PHerc0800 s0 +0.2002 [+0.0885, +0.2938]; s1 +0.1222 [+0.0295, +0.2123]; s2 +0.2336 [+0.1352, +0.3353]. On each PHerc0211 crop alone the CI includes 0; on their mean it does not.

Per crop, AUC, B − L1: w039 +0.1091 [+0.0358, +0.1815]; w035 crop 0 +0.1069 [+0.0253, +0.1902]; w035 crop 1 −0.0210 [−0.0913, +0.0529]; PHerc0211 cropA +0.0513 [−0.0335, +0.1281]; cropB +0.0032 [−0.0775, +0.0891]; PHerc0800 s0 +0.0258 [−0.0879, +0.1347]; s1 +0.0770 [−0.0153, +0.1715]; s2 +0.1890 [+0.0630, +0.2975].

## Secondary comparisons (means)

| Comparison | Metric | 8 crops | PHerc0211 A/B | PHerc0800 | PHerc0139 |
|---|---|---|---|---|---|
| L4 − L2 (2x applied to Lift9) | AUC | +0.0284 [−0.0026, +0.0584] | −0.0086 [−0.0521, +0.0368] | +0.0304 [−0.0202, +0.0753] | +0.0512 [−0.0007, +0.1083] |
| L4 − L2 | AP | +0.0730 [+0.0302, +0.1125] | +0.0491 [−0.0263, +0.1148] | +0.0858 [+0.0286, +0.1462] | +0.0761 [+0.0175, +0.1374] |
| L4 − L1 | AUC | +0.0514 [+0.0165, +0.0851] | +0.0164 [−0.0370, +0.0740] | +0.0406 [−0.0177, +0.0919] | +0.0856 [+0.0359, +0.1384] |
| B − L4 | AUC | +0.0162 [−0.0034, +0.0358] | +0.0108 [−0.0281, +0.0486] | +0.0567 [+0.0174, +0.0929] | −0.0206 [−0.0439, +0.0028] |
| C − L4 | AUC | +0.0606 [+0.0341, +0.0878] | +0.0483 [+0.0092, +0.0921] | +0.1342 [+0.0831, +0.1853] | −0.0048 [−0.0461, +0.0352] |
| C − L4 | AP | +0.0264 [−0.0086, +0.0630] | +0.0339 [−0.0226, +0.0847] | +0.0679 [−0.0041, +0.1447] | −0.0203 [−0.0583, +0.0169] |
| D − L4 | AUC | +0.0753 [+0.0481, +0.1023] | +0.0669 [+0.0242, +0.1154] | +0.1447 [+0.0980, +0.1917] | +0.0113 [−0.0313, +0.0503] |
| B − L2 | AUC | +0.0447 [+0.0122, +0.0764] | +0.0022 [−0.0461, +0.0456] | +0.0870 [+0.0182, +0.1470] | +0.0306 [−0.0195, +0.0877] |
| D − L2 | AUC | +0.1037 [+0.0729, +0.1333] | +0.0583 [+0.0078, +0.1118] | +0.1751 [+0.1081, +0.2296] | +0.0625 [+0.0079, +0.1177] |
| D − L3 | AUC | +0.1054 [+0.0744, +0.1360] | +0.0971 [+0.0436, +0.1494] | +0.1552 [+0.0999, +0.2072] | +0.0612 [+0.0078, +0.1165] |
| L2 − L1 | AUC | +0.0230 [+0.0058, +0.0419] | +0.0250 [−0.0101, +0.0628] | +0.0103 [−0.0230, +0.0422] | +0.0344 [+0.0051, +0.0633] |
| L3 − L2 | AUC | −0.0018 [−0.0146, +0.0089] | −0.0388 [−0.0738, −0.0061] | +0.0199 [−0.0132, +0.0462] | +0.0013 [−0.0163, +0.0188] |
| L1 − S1 (same 256³ protocol) | AUC | +0.0353 [+0.0067, +0.0604] | −0.0579 [−0.1177, −0.0015] | +0.0444 [−0.0115, +0.0993] | +0.0883 [+0.0366, +0.1378] |
| S1 − A | AUC | −0.0048 [−0.0323, +0.0236] | +0.0097 [−0.0443, +0.0651] | +0.0229 [−0.0286, +0.0790] | −0.0421 [−0.0897, +0.0023] |
| D − B (our model vs 2x alone) | AUC | +0.0590 [+0.0362, +0.0805] | +0.0561 [+0.0157, +0.0965] | +0.0881 [+0.0538, +0.1218] | +0.0319 [−0.0084, +0.0684] |
| B − A (effect of 2x on stos) | AUC | +0.0982 [+0.0617, +0.1338] | −0.0209 [−0.0978, +0.0530] | +0.1646 [+0.0894, +0.2328] | +0.1112 [+0.0574, +0.1671] |

With the matched protocol (L2), Lift9 scores a little higher than with L1 (+0.0230 AUC on the eight crops), but stays below B, C and D on the eight-crop mean. On PHerc0139 with 2x, Lift9 L4 ties our fine-tuned model (C − L4: −0.0048 AUC, within noise); PHerc0139 is Lift9's training scroll.

## Was Lift9 run correctly?

Confidence is reasonably high, with one limit:

- Weights: Lift9 v8b in the `stos` checkpoint format (`stos_9um_v8b_ema.pt`), sha256 `962646990a5e993e5aa9d5e4d36f7034e1dd20b272853f6accb42a931daf1093`, as published by the author.
- L1 follows the published protocol: 256³ windows, step 128, sigma = side/8 = 32, tile validity (8×8 tiles aligned to the global grid, as in Lift9's evaluator), no TTA.
- GPU bf16 vs CPU fp32: Spearman 0.9993 to 0.9998 on the checked runs. Zero-shot `stos` 1x and 2x on GPU reproduce the saved Phase 3 predictions (Spearman 0.999994 and 0.999997).
- Orientation check: Spearman correlation between L1 and native `stos` (same backbone) is positive on all eight crops (0.33 to 0.61), and L1 with flipped sign scores 1 − AUC. So the output is not inverted.
- Limit: there are no published Lift9 predictions on these crops, and the window geometry comes from our Phase 4 code.

## Reproducing

The scripts are included as they were run, with paths made relative. They are **not** turnkey:

- `scripts/prepare_crops.py` rebuilds the eight crops (CT sub-volume, surface points, normals, references, masks) with the same coordinates as Phase 4. It reads the crop list from `../ink3d_exp/phase3/crops_p3.json`, a sibling folder that is not in this repository; the same crop list is in `manifests/crops_p3.json` here. It uses locally cached meshes where present, otherwise it streams them from the public open-data bucket. For the PHerc0139 crops it expects the human-label arrays (`ink_crop.npy`, `sup_crop.npy` for w039 and `human_crops/<crop>_ink.npy`, `_sup.npy` for w035), which are not included and would have to be cut from the public PHerc0139 ink labels. It also compares the rebuilt references with saved Phase 4 reference arrays, which are not included; that line fails if they are missing.
- `scripts/infer_surface.py` runs a `stos`-format checkpoint on the rebuilt crops. `scripts/batch_gpu.sh` lists the runs and their options. The Lift9 weights must be downloaded from the author's release, and the original `stos` weights from `huggingface.co/scrollprize/stos`.
- `scripts/analyze.py` and `scripts/score_saved.py` score predictions. They read the saved Phase 3/4 prediction arrays of A–D and the Lift9 output arrays, none of which are included. To reproduce A–D, rerun the Phase 3/4 inference of this repository, or run `infer_9um.py` with the released weights for C and D.

Not included, because they are derived from scroll data (CC BY-NC 4.0) or are model weights: the crops, references, masks, label arrays, prediction arrays, figures, and all checkpoints.

## Files

```
results_gpu.json          scores, means, paired differences with CIs, orientation and GPU/CPU checks
results_gpu_points.json   point scores and checks
bootstrap_fast_check.json check that the fast weighted bootstrap matches scikit-learn on sampled replicates
crops_summary.json        crop ids, segments, origins, evaluated pixels, positive rate, reference type
scripts/                  prepare_crops.py, infer_surface.py, batch_gpu.sh, analyze.py, score_saved.py, stos_model.py
PLAN.md                   pre-registered configurations and metrics
```
