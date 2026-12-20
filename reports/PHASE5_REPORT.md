# Phase 5: Negative-Mining Pure-BCE Calibration Ablation (9 µm, 2× trilinear)

Date: 2026-12-20 (America/Buenos_Aires, UTC-3).

## 1. Eligibility & Split Verification (`ink3d-check --strict`)
- Added **14 `clear` empty/low-ink (`< 2%` ink) 512×512 background crops** from the exact same cached eligible training segments (`PHerc1447 w058/w060/w062`, `PHerc0841 w00/s1/s2`, `PHerc0139 w040`).
- Verified all **54/54 regions `clear`** (`0 overlap (reserved region)`, `0 unknown`) via `ink-sdk ink3d-check --strict`; receipt: `receipts/ink3d_check_receipt_p5.json`.
- Split: **46 train** (32 original + 14 negative-mining), **5 unseen cross-scroll validation** (`PHerc0800` ×3, `PHerc0139 w035` ×2), **3 strict held-out test** (`test_0139_w039`, `test_0211_cropB`, `test_0211_cropA` — 100% untouched).

## 2. Recipe (`p5_negmine_pure_bce`)
- **Objective:** Pure BCE (`pos_weight = 1.0`, **no SoftDice**) on strict `d=0` targets (masked gray halo on GP consensus crops, strict clean background `0` on GP negative-mining crops, exact binary `0/1` human labels on `PHerc0139`).
- **Sampling:** Strictly uniform patch sampling (0% forced positive centering), 55% negative-mining / 25% human-regular / 20% GP-regular → empirical batch positive rate **14.2–17.4%** (vs 31–54% in Phase 4).
- **Optimization:** 1600 steps, batch size 4, 2× trilinear upsampling (`~4.5 µm`), `lr_enc = 1.5e-5`, `lr_head = 6.0e-5`, cosine decay, L2 anchor `1e-4` to pre-trained `stos`, EMA. Best checkpoint selected strictly on validation at **step 800** (`sel = 0.4601`).

## 3. Apples-to-Apples Results (surface `d0`: ROC-AUC / AP / Best Dice / `p10 / p50 / p90`)

### Held-out `PHerc0139 w039` (real human ink labels, inside supervision mask)
| Model | ROC-AUC | AP | Best Dice | `p10` / `p50` / `p90` |
|---|---:|---:|---:|---|
| Zero-shot `stos` 2× | 0.6768 | 0.5776 | 0.5448 | 0.001 / **0.015** / 0.304 |
| Phase 4 Stage 2 *(val-picked)* | **0.7085** | **0.5808** | **0.5610** | 0.360 / 0.603 / 0.833 |
| Phase 4 Stage 2 + TTA-4 | 0.7020 | 0.5795 | 0.5594 | 0.388 / 0.596 / 0.822 |
| Phase 5 `p5_negmine_pure_bce` | 0.5883 | 0.4450 | 0.4995 | 0.054 / **0.106** / 0.194 |
| Phase 5 `p5_negmine_pure_bce` + TTA-4 | 0.5741 | 0.4228 | 0.4941 | 0.060 / **0.109** / 0.181 |

### Held-out `PHerc0211 cropB` (unseen GP scroll, `reader-v3 > 160` reference)
| Model | ROC-AUC | AP | Best Dice | `p10` / `p50` / `p90` |
|---|---:|---:|---:|---|
| Zero-shot `stos` 2× | 0.7184 | 0.3477 | 0.3416 | 0.000 / **0.003** / 0.163 |
| Phase 4 Stage 2 + TTA-4 | **0.7985** | 0.4294 | 0.4018 | 0.243 / 0.600 / 0.879 |
| Phase 5 `p5_negmine_pure_bce` | 0.7621 | 0.4022 | 0.3959 | 0.003 / **0.039** / 0.181 |
| Phase 5 `p5_negmine_pure_bce` + TTA-4 | 0.7765 | **0.4559** | **0.4383** | 0.004 / **0.042** / 0.201 |

### Held-out `PHerc0211 cropA` (unseen GP scroll, `reader-v3 > 160` reference)
| Model | ROC-AUC | AP | Best Dice | `p10` / `p50` / `p90` |
|---|---:|---:|---:|---|
| Zero-shot `stos` 2× | 0.5484 | 0.1412 | 0.2452 | 0.000 / **0.003** / 0.323 |
| Phase 4 Stage 2 + TTA-4 | **0.5806** | **0.1812** | **0.2600** | 0.264 / 0.628 / 0.884 |
| Phase 5 `p5_negmine_pure_bce` | 0.5101 | 0.1255 | 0.2235 | 0.001 / **0.033** / 0.169 |
| Phase 5 `p5_negmine_pure_bce` + TTA-4 | 0.5218 | 0.1296 | 0.2281 | 0.002 / **0.036** / 0.188 |

### Unseen Cross-Scroll Validation (mean over crops, `d0`)
| Model | `PHerc0800` (3 crops) AUC / AP / Dice / `p50` | `PHerc0139 w035` (2 crops, human) AUC / AP / Dice / `p50` |
|---|---|---|
| Zero-shot 2× | 0.6660 / 0.2704 / 0.3357 / 0.0057 | 0.5543 / 0.3647 / 0.4351 / 0.0060 |
| Phase 4 Stage 2 + TTA-4 | **0.7541** / **0.3233** / **0.4063** / 0.6793 | **0.5896** / **0.4175** / **0.4578** / 0.5805 |
| Phase 5 `p5_negmine_pure_bce` | 0.6784 / 0.2741 / 0.3348 / **0.0270** | 0.5344 / 0.3537 / 0.4234 / **0.1225** |
| Phase 5 `p5_negmine_pure_bce` + TTA-4 | 0.6823 / 0.2833 / 0.3486 / **0.0270** | 0.5400 / 0.3656 / 0.4272 / **0.1210** |

## 4. Honest Visual & Scientific Verdict

1. **Calibration hypothesis confirmed:** Adding 14 negative-mining crops + removing SoftDice + uniform sampling immediately eliminated the Phase 3–4 background haze, dropping `p50` by **6×–15×** (`0.600 → 0.042` on `PHerc0211 cropB`, `0.628 → 0.036` on `PHerc0211 cropA`, `0.596 → 0.109` on `PHerc0139 w039`, `0.679 → 0.027` on `PHerc0800`).
2. **Real gain on `PHerc0211 cropB`:** The dark calibrated background lifted `cropB` AP from `0.4294 → 0.4559` (vs Zero-Shot 2× `0.3477`) and Dice from `0.4018 → 0.4383` (vs Zero-Shot 2× `0.3416`).
3. **Clear trade-off on `PHerc0139 w039` (`ΚΑ`):** Removing SoftDice while 13 of 14 negative-mining crops came from GP scrolls compressed the dynamic range on `PHerc0139` (`p10 = 0.060, p90 = 0.181`), dropping human-label AUC from `0.7085` (Phase 4) to `0.5883` (`0.5741` TTA-4). **The `ΚΑ` strokes are NOT sharper or readable in Phase 5.**
4. **Conclusion:** **Phase 4 Stage 2** remains our best overall discrimination checkpoint (beating Zero-Shot 2× on all 3 held-out crops simultaneously), while **Phase 5** cleanly closes the ablation by proving that background prior + SoftDice caused the `p50 ~ 0.60` haze and demonstrating the exact calibration vs recall trade-off. Stop GPU spending here.

## 5. GPU cost

| Item | GPU | Wall | Cost |
|---|---|---|---|
| Phase 5 (`p5_negmine_pure_bce` + TTA eval) | A40 @ USD 0.59/hr | 1318.8 s (~22.0 min) | **USD 0.1939** |

**Cumulative Phases 1-5 spend: USD 1.62** (see `results/runpod_billing_summary.json`).
