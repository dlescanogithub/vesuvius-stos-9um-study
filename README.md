# vesuvius-stos-9um-study

Reproducible 5-phase empirical study adapting the public **2.4 µm 3D `stos`** ink model (`stos-25.57m-linear-fs4.pt`) to **9 µm Vesuvius Challenge Grand Prize scrolls** (`PHerc1447`, `PHerc0841`, `PHerc0800`, `PHerc0211`) plus `PHerc0139` human labels, ahead of the **Ink in 3D** deadline (January 10, 2027).

> **This repository contains code, crop coordinates, `ink3d-check` JSON receipts, and quantitative metrics only — no scroll images or CC BY-NC 4.0 derived data.**

## Compliance first

Every crop and every 2.5D teacher profile used in this study was audited with `ink-sdk ink3d-check --strict` **before** any GPU run. The final dataset has **54/54 crops `clear`** (0 `overlap (reserved region)`, 0 `unknown`), and both teachers (`reader-v3`, `argus-v3`) are `clear`.

The compliance tooling comes from two community PRs to `ink-sdk`:

- Training-overlap registry: https://github.com/LimeGS/ink-sdk/pull/72
- `ink3d-check` CLI and eligibility verification: https://github.com/LimeGS/ink-sdk/pull/73

Receipts: `receipts/`. Exact crop coordinates: `manifests/`.

Split used from Phase 3 onward: training crops from `PHerc1447`, `PHerc0841` and `PHerc0139` (w040/w041/w044 human labels); unseen cross-scroll validation on `PHerc0800` (3 crops) and `PHerc0139 w035` (2 crops); **3 strict held-out test crops**: `PHerc0139 w039` (human labels) and `PHerc0211 cropA` / `cropB` (`reader-v3 > 160` reference). Phase 5 added 14 `clear` empty/low-ink background crops (46 train).

## Summary on the 3 strict held-out 512×512 crops

Surface `d=0`, **ROC-AUC / AP / background median `p50`**:

| Method | `PHerc0139 w039` (human labels) | `PHerc0211 cropB` (unseen GP, `reader-v3`) | `PHerc0211 cropA` (unseen GP, `reader-v3`) |
|---|---|---|---|
| Zero-shot `stos` 1× (native 9 µm) | 0.532 / 0.410 / 0.002 | 0.688 / 0.316 / 0.001 | 0.596 / 0.175 / 0.002 |
| Zero-shot `stos` 3.9× + CDF-matching to 2.4 µm | — | — | **0.493** (collapsed to random) |
| Zero-shot `stos` 2× trilinear (`~4.5 µm`, no training) | 0.677 / 0.578 / 0.015 | 0.718 / 0.348 / 0.003 | 0.548 / 0.141 / 0.003 |
| Phase 2: Calibrated `reader-v3` distill (2×, 10 crops, TTA) | 0.649 / 0.520 / 0.736 | 0.785 / **0.479** / 0.669 | 0.574 / 0.180 / 0.709 |
| Phase 3: 2-teacher consensus + human labels (32 crops, Focal+Dice+TTA) | 0.680 / 0.555 / 0.651 | 0.776 / 0.368 / 0.659 | **0.600** / **0.213** / 0.658 |
| **Phase 4: Strict `d=0`, `pos_weight=1`, L2 anchor + Sobel (Stg2 / +TTA)** | **0.709** / **0.581** / 0.603 | **0.799** / 0.429 / 0.600 | 0.581 / 0.181 / 0.628 |
| Phase 5: +14 empty-bg crops, pure BCE (no SoftDice, +TTA) | 0.574 / 0.423 / **0.109** | 0.777 / 0.456 / **0.042** | 0.522 / 0.130 / **0.036** |

Unseen cross-scroll validation on `PHerc0800` (3-crop mean AUC) also rose from `0.666` (zero-shot 2×) to `0.754` in Phase 4 Stage 2 + TTA (up to `0.801` on `s0`).

**Honest limitation:** no newly legible letters. The `ΚΑ` strokes on `PHerc0139 w039` are still not readable in any trained output; the distilled maps keep a higher background and softer strokes than zero-shot 2× until Phase 5, which cleans the background but loses ranking on `w039`.

## 5 practical takeaways

1. **Don't CDF-match 9 µm GP scans (113–116 keV) to 2.4 µm `stos` histograms.** It collapsed zero-shot AUC from `0.585` to `0.493` on `PHerc0211` (and `0.665 → 0.489` on `PHerc1447`). Raw intensity + trilinear upsampling works far better.
2. **Watch out for `reader-v3`'s TIF background floor (~68/255).** Raw `reader-v3` predictions on 9 µm GP scrolls sit around ~68/255 even on empty papyrus. Calibrating the floor + intersecting `reader-v3` with `argus-v3` (and masking the ambiguous gray halo) gives much cleaner distillation targets.
3. **Free 2× trilinear lift.** Simply upsampling 9 µm CT 2× (`~4.5 µm`) with zero-shot `stos` lifts `PHerc0139 w039` human AUC from `0.532 → 0.677` and `PHerc0211 cropB` from `0.688 → 0.718`, with zero training.
4. **Hybrid 2-teacher + human-label distillation with an L2 anchor beats zero-shot 2× on all 3 held-out crops simultaneously.** Phase 4 Stage 2: `0.709` on `w039`, `0.799` on `cropB`, `0.581` on `cropA`, and `0.754` on unseen `PHerc0800`, using only 32 training crops and about USD 0.31 of A40 time.
5. **Calibration vs. SoftDice trade-off.** Training on ink-rich crops + SoftDice leaves a high background median (`p50 ~ 0.60`). Phase 5 confirmed the cause: adding 14 empty-background `clear` crops + pure BCE dropped `p50` 6×–15× (`0.042` on `cropB`, raising AP `0.429 → 0.456`), but dropping SoftDice with GP-heavy negatives compressed recall on `PHerc0139`. A full-scale run should keep balanced whole-scroll negative mining across both domains plus a light Dice term.

## Compute

Total verified GPU compute on RunPod across all 5 phases: **USD 1.62** (RTX 4090 for Phase 1, A40 for Phases 2–5). Per-phase breakdown: `results/runpod_billing_summary.json`.

## Repository layout

```
scripts/     discovery, training and evaluation scripts (Phases 1-5)
manifests/   crop coordinate manifests (JSON coordinates only)
receipts/    ink-sdk ink3d-check --strict JSON receipts (3/3, 15/15, 40/40, 54/54 clear)
results/     metrics JSON per phase + sanitized GPU cost summary
reports/     per-phase ablation reports (Markdown)
```

| Phase | Scripts | Report |
|---|---|---|
| 1 — zero-shot signal test (1×, 3.9×, CDF-matching) | `scripts/run_signal_test.py` | `reports/SIGNAL_TEST_REPORT.md` |
| 2 — `reader-v3` distillation, uncalibrated then calibrated | `scripts/train_distill_9um.py`, `scripts/train_distill_9um_v2.py` | `reports/PHASE2_REPORT.md` |
| 3 — 2-teacher consensus + human labels | `scripts/discover_crops_p3.py`, `scripts/train_distill_9um_p3.py` | `reports/PHASE3_REPORT.md` |
| 4 — strict `d=0`, L2 anchor, Sobel, two stages | `scripts/train_distill_9um_p4.py` | `reports/PHASE4_REPORT.md` |
| 5 — negative mining + pure BCE | `scripts/discover_negmine_p5.py`, `scripts/train_distill_9um_p5.py` | `reports/PHASE5_REPORT.md` |

## Reproducing

- Data is streamed from the public Vesuvius Challenge open-data bucket (`https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com`); the `stos` model code and checkpoint are downloaded from `ScrollPrize/villa` and `huggingface.co/scrollprize/stos`.
- Working directory: set `WORK_DIR` (defaults are relative, e.g. `./work_p4`). Discovery scripts use `OUT_DIR` (Phase 3) and `P3_DIR` / `P5_DIR` (Phase 5), defaulting to the current directory. Put the crop manifests (`crops_p3.json` / `crops_p5.json`) from `manifests/` into the working directory.
- Python dependencies: `numpy`, `scipy`, `scikit-learn`, `torch`, `tifffile`, `zarr`, `fsspec`, `Pillow`, `matplotlib`.
- Audit crops with `ink-sdk ink3d-check --strict` using the region manifests in `manifests/` before training.
- The scripts also write prediction arrays, figures and checkpoints into `WORK_DIR`; those are derived from scroll data (CC BY-NC 4.0) and are excluded by `.gitignore`.
- Note: one provenance string in `receipts/ink3d_check_receipt_p3_p4.json` (the `argus-v3` teacher profile) had a scroll name redacted; otherwise the receipts are the unmodified `ink3d-check` output.

## Attribution and license

- `stos` model and checkpoint: [`ScrollPrize/stos`](https://huggingface.co/scrollprize/stos) / [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa).
- Compliance checker: [`LimeGS/ink-sdk`](https://github.com/LimeGS/ink-sdk) (`ink3d-check --strict`).
- Scroll data, segments and 2.5D ink predictions (`reader-v3`, `argus-v3`): [Vesuvius Challenge](https://scrollprize.org) open data, licensed **CC BY-NC 4.0**. None of that data, nor images or arrays derived from it, is included here.
- Code in this repository: **MIT License** (see `LICENSE`), Copyright 2026 Diego Lescano.
