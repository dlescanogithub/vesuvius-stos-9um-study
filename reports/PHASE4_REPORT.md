# Phase 4: Two-Stage Sharp 9 µm 3D Ink Distillation (strict d=0, pos_weight=1.0, L2 anchor, Sobel edge pass)

Date: 2026-12-20, ~14:55 ART.

## 1. Eligibility & Split Verification
- Verified `receipts/ink3d_check_receipt_p3_p4.json` and `manifests/crops_p3.json`: **40/40 regions `clear`**, 0 `overlap (reserved region)`, 0 `unknown`, both teacher profiles (`ink_9um@reader-v3`, `ink_9um@argus-v3`) `clear`.
- Exact same split as Phase 3: **32 train** (10 PHerc1447, 10 PHerc0841, 12 PHerc0139 w040/w041/w044 human labels), **5 unseen cross-scroll validation** (3 PHerc0800, 2 PHerc0139 w035 human labels), **3 strict held-out test** (`test_0139_w039`, `test_0211_cropB`, `test_0211_cropA`).

## 2. Phase 4 Recipe (Addressing Phase 3 & CPU Check Root Causes)
1. **Natural calibration:** `pos_weight = 1.0` (removed Phase 3's `pos_weight = 1.8`).
2. **Strict `d=0` surface supervision:** removed the `±1` voxel normal tube dilation during training.
3. **Masked high-confidence binarized teacher targets:** on the 20 GP consensus crops, supervised only clear background (`y_cons <= 0.15`, both teachers `<= 0.22` → `0.0`) and clear ink (`y_cons >= 0.55`, both teachers `>= 0.45` → `1.0`), masking the ambiguous gray halo with `weight = 0.0`. On the 12 PHerc0139 human-label crops, used exact binary `0/1` labels with `weight = 1.0`.
4. **Preserve pre-trained `stos` stroke filters:** gentler LR (Stage 1: enc `1.5e-5`, head `6.0e-5`; Stage 2: 0.3× LR enc `4.5e-6`, head `1.8e-5`), AdamW `weight_decay = 0.0`, and explicit L2 anchor `1e-4 * ||theta - theta_pretrained||^2` toward the public `stos` checkpoint.
5. **Two sequential stages in one A40 session:**
   - **Stage 1 (`p4_stage1_sharp_hybrid`, 1800 steps, 2×):** 50% human + 50% masked GP consensus, `BCE(pos_weight=1.0) + 0.5 * SoftDice + L2 anchor`, EMA. Best checkpoint selected strictly on validation: step 1800 (`sel = 0.4943`).
   - **Stage 2 (`p4_stage2_human_sharpen`, 700 steps from Stage 1 best, 2×):** 80% human + 20% masked GP consensus, contiguous `48×48` 2D surface patches on `d=0`, `BCE(pos_weight=1.0) + 0.5 * SoftDice + 0.25 * 2D Sobel Edge Loss + L2 anchor`, EMA. Monotonically improved validation every eval to step 700 (`sel = 0.5038`).

## 3. Apples-to-Apples Results (surface `d0`: ROC-AUC / AP / Best Dice / `p50`)

All Phase 4 rows come from `results/metrics_p4.json`; Phase 2 and Phase 3 rows were re-scored on the exact same held-out references and masks from their saved `preds/*.npy` files so `p50` and all metrics are 100% comparable.

### Held-out `PHerc0139 w039` (real human ink labels, inside supervision mask)
| Model | ROC-AUC | AP | Best Dice | `p10` / `p50` / `p90` |
|---|---:|---:|---:|---|
| Zero-shot `stos` 2× (P4 run) | 0.6768 | 0.5776 | 0.5448 | 0.001 / **0.015** / 0.304 |
| Phase 2 `cal_2x_full_raw` + TTA-4 | 0.6485 | 0.5203 | 0.5196 (best over the 0.45–0.99 grid; 0.5101 on the Phase 2 grid 0.50–0.99) | 0.544 / 0.736 / 0.876 |
| Phase 3 `hybrid_bce` | 0.7077 | **0.5846** | 0.5590 | 0.565 / 0.737 / 0.892 |
| Phase 3 `hybrid_focal_dice` + TTA-4 *(P3 val-picked)* | 0.6803 | 0.5552 | 0.5438 | 0.566 / 0.651 / 0.759 |
| Phase 4 Stage 1 (`p4_stage1_sharp_hybrid`) | 0.6936 | 0.5643 | 0.5510 | 0.339 / 0.547 / 0.761 |
| Phase 4 Stage 1 + TTA-4 | 0.6854 | 0.5626 | 0.5473 | 0.359 / 0.542 / 0.746 |
| **Phase 4 Stage 2 (`p4_stage2_human_sharpen`) *(P4 val-picked)*** | **0.7085** | 0.5808 | **0.5610** | 0.360 / 0.603 / 0.833 |
| Phase 4 Stage 2 + TTA-4 | 0.7020 | 0.5795 | 0.5594 | 0.388 / 0.596 / 0.822 |

### Held-out `PHerc0211 cropB` (unseen GP scroll, `reader-v3 > 160` reference)
| Model | ROC-AUC | AP | Best Dice | `p10` / `p50` / `p90` |
|---|---:|---:|---:|---|
| Zero-shot `stos` 2× (P4 run) | 0.7184 | 0.3477 | 0.3416 | 0.000 / **0.003** / 0.163 |
| Phase 2 `cal_2x_full_raw` + TTA-4 | 0.7852 | **0.4791** | **0.4732** | 0.468 / 0.669 / 0.885 |
| Phase 3 `hybrid_bce` | 0.7364 | 0.3140 | 0.3543 | 0.583 / 0.744 / 0.877 |
| Phase 3 `hybrid_focal_dice` + TTA-4 | 0.7759 | 0.3679 | 0.3739 | 0.552 / 0.659 / 0.779 |
| Phase 4 Stage 1 | 0.7705 | 0.4126 | 0.3936 | 0.196 / 0.533 / 0.831 |
| Phase 4 Stage 1 + TTA-4 | 0.7942 | 0.4356 | 0.4077 | 0.225 / 0.557 / 0.837 |
| Phase 4 Stage 2 | 0.7772 | 0.4184 | 0.3954 | 0.215 / 0.578 / 0.877 |
| **Phase 4 Stage 2 + TTA-4** | **0.7985** | 0.4294 | 0.4018 | 0.243 / 0.600 / 0.879 |

### Held-out `PHerc0211 cropA` (unseen GP scroll, `reader-v3 > 160` reference)
| Model | ROC-AUC | AP | Best Dice | `p10` / `p50` / `p90` |
|---|---:|---:|---:|---|
| Zero-shot `stos` 2× (P4 run) | 0.5484 | 0.1412 | 0.2452 | 0.000 / **0.003** / 0.323 |
| Phase 2 `cal_2x_full_raw` + TTA-4 | 0.5735 | 0.1798 | 0.2444 | 0.514 / 0.709 / 0.900 |
| Phase 3 `hybrid_bce` | 0.5748 | 0.1849 | 0.2444 | 0.616 / 0.767 / 0.884 |
| **Phase 3 `hybrid_focal_dice` + TTA-4** | **0.6004** | **0.2130** | **0.2726** | 0.554 / 0.658 / 0.772 |
| Phase 4 Stage 1 | 0.5560 | 0.1612 | 0.2428 | 0.209 / 0.574 / 0.849 |
| Phase 4 Stage 1 + TTA-4 | 0.5711 | 0.1730 | 0.2535 | 0.231 / 0.581 / 0.840 |
| Phase 4 Stage 2 | 0.5645 | 0.1685 | 0.2476 | 0.241 / 0.625 / 0.894 |
| Phase 4 Stage 2 + TTA-4 | 0.5806 | 0.1812 | 0.2600 | 0.264 / 0.628 / 0.884 |

### Unseen Cross-Scroll Validation (mean over crops, `d0`)
| Model | `PHerc0800` (3 crops) AUC / AP / Dice / `p50` | `PHerc0139 w035` (2 crops, human) AUC / AP / Dice / `p50` |
|---|---|---|
| Zero-shot 2× | 0.6660 / 0.2704 / 0.3357 / 0.0055 | 0.5543 / 0.3647 / 0.4351 / 0.0062 |
| Phase 4 Stage 1 | 0.7317 / 0.3158 / 0.3981 / 0.6067 | 0.5518 / 0.3779 / 0.4351 / 0.5448 |
| Phase 4 Stage 1 + TTA-4 | 0.7444 / 0.3204 / 0.4009 / 0.6190 | 0.5773 / 0.4057 / 0.4487 / 0.5396 |
| Phase 4 Stage 2 | 0.7435 / 0.3195 / 0.4071 / 0.6663 | 0.5620 / 0.3900 / 0.4425 / 0.5827 |
| **Phase 4 Stage 2 + TTA-4** | **0.7541** / **0.3233** / **0.4063** / 0.6793 | **0.5896** / **0.4175** / **0.4578** / 0.5807 |

## 4. Background Calibration (`p50`) & Honest Visual Assessment

**What improved:**
- **Quantitative consistency:** Phase 4 Stage 2 is the first single validation-selected checkpoint that simultaneously achieves the best `d0` human-label AUC/Dice on `w039` (`0.7085` / `0.5610`, vs Zero-shot 2× `0.6768` / `0.5448`) **and** the highest AUC across all phases on `PHerc0211 cropB` (**`0.7985`** with TTA-4, up from Phase 2's `0.7852` and Phase 3's `0.7759`), while beating Zero-shot 2× on `cropA` (`0.5806` vs `0.5484`).
- **Dynamic range vs Phase 3:** Removing `pos_weight=1.8` and the `±1` normal tube dropped `p10` from `0.565–0.616` down to `0.196–0.388` and `p50` from `0.737–0.767` down to `0.533–0.628`. Visually, Phase 4 recovers dark purple/black background pockets that were completely washed out in Phase 3 BCE.

**What did NOT happen (honest negative finding):**
- **`p50` did NOT drop near 0 (`< 0.15`):** it remained around `0.53–0.63`. The cause is clear from the crop statistics: inside our 32 ink-rich crops (especially `PHerc0139` human masks with `pos_sup = 0.31–0.54`), the supervised positive rate is ~35–45% (vs ~2–5% on whole scrolls), and `0.5 * SoftDice` + 40–45% positive center sampling keeps the empirical batch positive rate near ~0.45–0.50.
- **Strokes are NOT visibly sharper than Zero-Shot 2×, and `ΚΑ` on `w039` is still NOT readable:** Zero-Shot 2× (`p50 = 0.003–0.015`) still has a much cleaner black background and tighter local activations, whereas Phase 4 still outputs broad clouds with a medium-orange/purple background.

## 5. GPU cost

| Item | GPU | Wall | Cost |
|---|---|---|---|
| Phase 4 (Stages 1 + 2 + TTA eval) | A40 @ USD 0.59/hr | 1936.7 s (~32.3 min) | **USD 0.3141** |

See `results/runpod_billing_summary.json` for all phases.
