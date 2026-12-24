# vesuvius-stos-9um-study

A 3D ink model for **~9 µm** Vesuvius Challenge scans, plus the reproducible study that produced it. The model is the public 2.4 µm `stos` model, fine-tuned on 9 µm crops with 2x upsampling. With `--original-stos`, the same script runs the original `stos` with 2x upsampling.

> **This repository contains code, crop coordinates, `ink3d-check` JSON receipts, and quantitative metrics only — no scroll images or CC BY-NC 4.0 derived data.**

## Use the model

<!-- USAGE_BLOCK_START -->
Requirements: Python >= 3.12. Tested on CPU with Python 3.12 and 3.13 (Linux x86_64).

```bash
git clone https://github.com/dlescanogithub/vesuvius-stos-9um-study.git
cd vesuvius-stos-9um-study
pip install -r requirements-infer.txt
```

The weights are `stos_9um_p4_stage2_inference.pt` (102,398,634 bytes, sha256 `13ed91193161648d4d3b1060a7d09ea262eb55ff72b02892acb996a8b5118cdd`), attached to the [v0.2.0 release](https://github.com/dlescanogithub/vesuvius-stos-9um-study/releases/tag/v0.2.0). If you do not pass `--weights`, the script downloads them and checks the sha256.

**Stream a public scan.** This runs the model on a 128x128 crop of PHerc0139 w039, reading the CT and the surface from the open-data bucket:

```bash
S3=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com

python infer_9um.py \
  --volume $S3/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr \
  --tifxyz $S3/PHerc0139/segments/20260302000000-w039_2026030210/mesh/20260302000000-on-20250728140407-9.362um.tifxyz \
  --r0 4400 --c0 2500 --size 128 \
  --device cpu --out pred_w039
```

**Local volume.** `--volume` also accepts a local zarr folder (zarr v2 or v3) or a local `.npy` file (zyx, uint8; uint16 is shifted down to 8 bits). A `.npy` URL is not accepted. If the local file is a cropped sub-volume, give the zyx voxel of the full scan where it starts with `--volume-origin Z Y X`; without it the result is wrong, or the script stops and asks for it. `--tifxyz` accepts a local tifxyz folder or its public URL.

```bash
# local .npy that is a cropped sub-volume starting at zyx 4256 3117 4094 of the scan
python infer_9um.py --volume ct_sub_w039.npy --volume-origin 4256 3117 4094 \
  --tifxyz path/to/w039_tifxyz --r0 4400 --c0 2500 --size 128 \
  --weights stos_9um_p4_stage2_inference.pt --device cpu --out pred_w039

# local zarr (v2 or v3), same origin rule
python infer_9um.py --volume ct_sub_w039.zarr --volume-origin 4256 3117 4094 \
  --tifxyz path/to/w039_tifxyz --r0 4400 --c0 2500 --size 128 \
  --weights stos_9um_p4_stage2_inference.pt --device cpu --out pred_w039
```

On the small w039 crop, the streamed run and the local .npy and zarr runs gave bit-identical outputs.

**Original stos.** `--original-stos` runs the original public `stos` with the same 2x upsampling, instead of the fine-tuned weights. It downloads `stos-25.57m-linear-fs4.pt` from Hugging Face and checks its sha256.

```bash
python infer_9um.py \
  --volume $S3/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr \
  --tifxyz $S3/PHerc0139/segments/20260302000000-w039_2026030210/mesh/20260302000000-on-20250728140407-9.362um.tifxyz \
  --r0 4400 --c0 2500 --size 128 --original-stos --device cpu --out pred_w039_orig_stos
```

**Outputs.** For `--out pred_w039` the script writes `pred_w039.npy` (float32 ink probability on the surface, NaN where there is no valid surface or no CT), `pred_w039.tif` (the same array) and `pred_w039.png` (8-bit preview, stretched to the 1-99 percentile by default). It also prints a JSON summary. The crop is chosen in segment pixels with `--r0`, `--c0` and `--size` (default 512), or `--rows`/`--cols`. `--tta` averages 4 flip views and is about 4x slower. `python infer_9um.py --help` lists all options.

**Time and memory on CPU.** These depend on the machine and on what else is running on it.

| Run | Time | Peak memory |
|---|---|---|
| 128x128 crop, 2 threads | 74-79 s | about 1.5 GB |
| 128x128 crop, fresh install, shared machine | 162 s | 1.5 GB |
| 512x512 crop, no TTA, 6 threads (w039) | 273 s; up to 630 s on a shared machine | about 2.5 GB |
| 512x512 crop, with TTA, 6 threads (w039) | 1909 s | 2.6 GB |

GPU runs through `infer_9um.py` have not been tested.

**Crop size changes the map.** The sliding windows are chosen from the surface points inside the selected crop, so a 128x128 run does not give exactly the same pixels as the same area inside a 512x512 run. To reproduce the study numbers, use `--size 512` with the study's `--r0` and `--c0`.

**Notebook.** [notebooks/stos_9um_inference_colab.ipynb](notebooks/stos_9um_inference_colab.ipynb) ([open in Colab](https://colab.research.google.com/github/dlescanogithub/vesuvius-stos-9um-study/blob/main/notebooks/stos_9um_inference_colab.ipynb)) installs the requirements, streams the small w039 crop and shows the map. It was run locally on CPU with Python 3.13. It ran from top to bottom in Google Colab on the free CPU runtime (2026-12-24), in about 8 minutes. During installation, pip prints dependency-conflict messages about `numba` and `datasets`; the notebook still runs to the end.

**Tests.** `python -m unittest discover -s tests -v` runs the tests on synthetic data only. No scroll data or downloaded weights are needed.

**Reproduction.** On CPU, `infer_9um.py` reproduces the saved study maps for PHerc0139 w039 and PHerc0211 cropB (with and without TTA) and PHerc0211 cropA (without TTA): Spearman correlation with the saved map of at least 0.9997, and AUC and AP within about 0.001 of the saved values.
<!-- USAGE_BLOCK_END -->

Weights: `stos_9um_p4_stage2_inference.pt`, 102,398,634 bytes, sha256 `13ed91193161648d4d3b1060a7d09ea262eb55ff72b02892acb996a8b5118cdd`. Details: [MODEL_CARD.md](MODEL_CARD.md).

## Results

One configuration throughout: **Phase 4 Stage 2 with 4-view flip test-time augmentation (TTA)**. Surface `d=0`, **ROC-AUC / AP**. The three held-out crops were not used for training or model selection.

| Model | `PHerc0139 w039` (human labels) | `PHerc0211 cropB` (`reader-v3` reference) | `PHerc0211 cropA` (`reader-v3` reference) | Mean over 8 crops |
|---|---|---|---|---|
| Original `stos`, native 9 µm | 0.532 / 0.410 | 0.712 / 0.282 | 0.596 / 0.192 | 0.533 / 0.237 |
| Original `stos`, 2x upsampling, no training | 0.677 / 0.578 | 0.718 / 0.348 | 0.548 / 0.141 | 0.631 / 0.326 |
| **Fine-tuned model (this release), with TTA** | **0.702 / 0.580** | **0.799 / 0.429** | **0.581 / 0.181** | **0.690 / 0.374** |
| Fine-tuned model, without TTA | 0.709 / 0.581 | 0.777 / 0.418 | 0.565 / 0.169 | 0.676 / 0.363 |

- The 8 crops are the 3 held-out crops plus 5 validation crops (3 from `PHerc0800`, 2 from `PHerc0139 w035`), which were used to select the model.
- 2x upsampling alone gives the original `stos` a better AUC than native 9 µm on 7 of the 8 crops (mean 0.533 to 0.631). It is worse on `PHerc0211 cropA` (0.596 to 0.548).
- With or without TTA, the fine-tuned model has a higher AUC than `stos` with 2x on all three held-out crops. On the human labels of `w039` the gain over 2x alone is small, and AP is almost unchanged.
- Comparison with Lift9, independent public work on the same problem: [comparison_lift9/](comparison_lift9/README.md).

## Limits

- **No new letters are readable.** The `ΚΑ` strokes on `PHerc0139 w039` are not readable in any output of this study.
- **High background.** The fine-tuned maps have a median predicted value of about 0.60 per crop, against 0.003 to 0.015 for `stos` with 2x, so they look greyer.
- **References.** The `PHerc0211` and `PHerc0800` references come from 2.5D models, not human labels. The `PHerc0211` reference comes from `reader-v3`, which was also one of the teachers of the fine-tuned model.
- **Small tests.** Eight small crops; small differences can be noise. On `PHerc0211 cropA`, native `stos` (0.596) scores above the fine-tuned model.

## Licences

- Code in this repository: **MIT** (see `LICENSE`), Copyright 2026 Diego Lescano.
- Model weights: **CC BY-NC 4.0** (https://creativecommons.org/licenses/by-nc/4.0/). The training data is CC BY-NC 4.0 (https://scrollprize.org/data). See [WEIGHTS_LICENSE.md](WEIGHTS_LICENSE.md).
- Third-party code and credits: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Scroll data, segments and 2.5D ink predictions (`reader-v3`, `argus-v3`): [Vesuvius Challenge](https://scrollprize.org) open data, **CC BY-NC 4.0**. None of that data, nor images or arrays derived from it, is included here.

## Links

- Model card: [MODEL_CARD.md](MODEL_CARD.md)
- Weights licence: [WEIGHTS_LICENSE.md](WEIGHTS_LICENSE.md)
- Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- Lift9 comparison: [comparison_lift9/](comparison_lift9/README.md)
- Phase reports: [reports/](reports/)
- Base model: [`ScrollPrize/stos`](https://huggingface.co/scrollprize/stos) / [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa)
- Eligibility checker: [`LimeGS/ink-sdk`](https://github.com/LimeGS/ink-sdk) (`ink3d-check --strict`)

---

# The study

Reproducible 5-phase empirical study adapting the public **2.4 µm 3D `stos`** ink model (`stos-25.57m-linear-fs4.pt`) to **9 µm Vesuvius Challenge Grand Prize scrolls** (`PHerc1447`, `PHerc0841`, `PHerc0800`, `PHerc0211`) plus `PHerc0139` human labels, ahead of the **Ink in 3D** deadline (January 10, 2027).

## Compliance first

Every crop and every 2.5D teacher profile used in this study was audited with `ink-sdk ink3d-check --strict` **before** any GPU run. The final dataset has **54/54 crops `clear`** (0 `overlap (reserved region)`, 0 `unknown`), and both teachers (`reader-v3`, `argus-v3`) are `clear`.

The compliance tooling comes from two community PRs to `ink-sdk`:

- Training-overlap registry: https://github.com/LimeGS/ink-sdk/pull/72
- `ink3d-check` CLI and eligibility verification: https://github.com/LimeGS/ink-sdk/pull/73

Receipts: `receipts/`. Exact crop coordinates: `manifests/`.

Split used from Phase 3 onward: training crops from `PHerc1447`, `PHerc0841` and `PHerc0139` (w040/w041/w044 human labels); unseen cross-scroll validation on `PHerc0800` (3 crops) and `PHerc0139 w035` (2 crops); **3 strict held-out test crops**: `PHerc0139 w039` (human labels) and `PHerc0211 cropA` / `cropB` (`reader-v3 > 160` reference). Phase 5 added 14 `clear` empty/low-ink background crops (46 train).

## Summary on the 3 strict held-out 512×512 crops

Surface `d=0`, **ROC-AUC / AP / background median `p50`**. Each row uses one configuration; the TTA rows use 4-view flip TTA.

| Method | `PHerc0139 w039` (human labels) | `PHerc0211 cropB` (unseen GP, `reader-v3`) | `PHerc0211 cropA` (unseen GP, `reader-v3`) |
|---|---|---|---|
| Zero-shot `stos` 1× (native 9 µm) | 0.532 / 0.410 / 0.002 | 0.712 / 0.282 / 0.001 | 0.596 / 0.192 / 0.002 |
| Zero-shot `stos` 3.9× + CDF-matching to 2.4 µm | — | — | **0.493** (collapsed to random) |
| Zero-shot `stos` 2× trilinear (`~4.5 µm`, no training) | 0.677 / 0.578 / 0.015 | 0.718 / 0.348 / 0.003 | 0.548 / 0.141 / 0.003 |
| Phase 2: Calibrated `reader-v3` distill (2×, 10 crops, TTA) | 0.649 / 0.520 / 0.736 | 0.785 / **0.479** / 0.669 | 0.574 / 0.180 / 0.709 |
| Phase 3: 2-teacher consensus + human labels (32 crops, Focal+Dice+TTA) | 0.680 / 0.555 / 0.651 | 0.776 / 0.368 / 0.659 | **0.600** / **0.213** / 0.658 |
| Phase 4 Stage 2 (strict `d=0`, `pos_weight=1`, L2 anchor + Sobel), no TTA | **0.709** / **0.581** / 0.603 | 0.777 / 0.418 / 0.578 | 0.565 / 0.169 / 0.625 |
| **Phase 4 Stage 2, + TTA** (released model) | 0.702 / 0.580 / 0.596 | **0.799** / 0.429 / 0.600 | 0.581 / 0.181 / 0.628 |
| Phase 5: +14 empty-bg crops, pure BCE (no SoftDice, +TTA) | 0.574 / 0.423 / **0.109** | 0.777 / 0.456 / **0.042** | 0.522 / 0.130 / **0.036** |

The zero-shot 1× row uses the Phase 3–5 inference protocol. The Phase 2 runs used a different Gaussian blending width (sigma = side/8 instead of side/4), and their zero-shot 1× baseline differs: `cropB` 0.688 / 0.316 and `cropA` 0.611 / 0.178, with `w039` 0.499 / 0.392 (see `reports/PHASE3_REPORT.md`, section 2). The `p50` values of the 1× row are not stored in `results/*.json`.

Unseen cross-scroll validation on `PHerc0800` (3-crop mean AUC) also rose from `0.666` (zero-shot 2×) to `0.754` in Phase 4 Stage 2 + TTA (up to `0.801` on `s0`).

**Honest limitation:** no newly legible letters. The `ΚΑ` strokes on `PHerc0139 w039` are still not readable in any trained output; the distilled maps keep a higher background and softer strokes than zero-shot 2× until Phase 5, which cleans the background but loses ranking on `w039`.

## 5 practical takeaways

1. **Don't CDF-match 9 µm GP scans (113–116 keV) to 2.4 µm `stos` histograms.** It collapsed zero-shot AUC from `0.585` to `0.493` on `PHerc0211`; on `PHerc1447` it went from `0.507` to `0.513`, practically no change. Raw intensity + trilinear upsampling works far better.
2. **Watch out for `reader-v3`'s TIF background floor (~68/255).** Raw `reader-v3` predictions on 9 µm GP scrolls sit around ~68/255 even on empty papyrus. Calibrating the floor + intersecting `reader-v3` with `argus-v3` (and masking the ambiguous gray halo) gives much cleaner distillation targets.
3. **Free 2× trilinear lift.** Simply upsampling 9 µm CT 2× (`~4.5 µm`) with zero-shot `stos` lifts `PHerc0139 w039` human AUC from `0.532 → 0.677` and `PHerc0211 cropB` from `0.712 → 0.718`, with zero training.
4. **Hybrid 2-teacher + human-label distillation with an L2 anchor beats zero-shot 2× on all 3 held-out crops, both with and without TTA.** Phase 4 Stage 2 with TTA: `0.702` on `w039`, `0.799` on `cropB`, `0.581` on `cropA`; without TTA: `0.709`, `0.777`, `0.565`; zero-shot 2×: `0.677`, `0.718`, `0.548`. With TTA it reaches `0.754` on unseen `PHerc0800`. It uses 32 training crops and about USD 0.31 of A40 time.
5. **Calibration vs. SoftDice trade-off.** Training on ink-rich crops + SoftDice leaves a high background median (`p50 ~ 0.60`). Phase 5 confirmed the cause: adding 14 empty-background `clear` crops + pure BCE dropped `p50` 6×–15× (`0.042` on `cropB`, raising AP `0.429 → 0.456`), but dropping SoftDice with GP-heavy negatives compressed recall on `PHerc0139`. A full-scale run should keep balanced whole-scroll negative mining across both domains plus a light Dice term.

## Compute

Total verified GPU compute on RunPod across all 5 phases: **USD 1.62** (RTX 4090 for Phase 1, A40 for Phases 2–5). Per-phase breakdown: `results/runpod_billing_summary.json`.

## Repository layout

```
infer_9um.py    inference on a 9 µm surface crop (fine-tuned model or original stos with 2x)
stos_model.py   stos model definition used by infer_9um.py
scripts/        discovery, training and evaluation scripts (Phases 1-5)
manifests/      crop coordinate manifests (JSON coordinates only)
receipts/       ink-sdk ink3d-check --strict JSON receipts (3/3, 15/15, 40/40, 54/54 clear)
results/        metrics JSON per phase + sanitized GPU cost summary
reports/        per-phase ablation reports (Markdown)
comparison_lift9/  comparison with Lift9 v8b on the 8 evaluation crops
MODEL_CARD.md   model card of the released weights
WEIGHTS_LICENSE.md  licence of the released weights (CC BY-NC 4.0)
THIRD_PARTY_NOTICES.md  third-party code notices and credits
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
- Python dependencies: `numpy`, `scipy`, `scikit-learn`, `torch`, `tifffile`, `zarr`, `fsspec`, `Pillow`, `matplotlib`. For inference only, see `requirements-infer.txt` (Python >= 3.12).
- Audit crops with `ink-sdk ink3d-check --strict` using the region manifests in `manifests/` before training.
- The scripts also write prediction arrays, figures and checkpoints into `WORK_DIR`; those are derived from scroll data (CC BY-NC 4.0) and are excluded by `.gitignore`.
- Inference protocol: Phase 1 and Phase 2 blend overlapping windows with sigma = side/8; Phases 3–5 use sigma = side/4. This is why the zero-shot baselines differ slightly between phases.
- Note: one provenance string in `receipts/ink3d_check_receipt_p3_p4.json` (the `argus-v3` teacher profile) had a scroll name redacted; otherwise the receipts are the unmodified `ink3d-check` output.

## Corrections (2026-12-24)

- Takeaway 1 said CDF-matching changed `PHerc1447` AUC from `0.665` to `0.489`. `results/metrics_p1.json` gives `0.5074` (native) and `0.5127` (CDF-matching): practically no change. The `0.665` is the Phase 2 validation mean on `PHerc1447 w062`, not the Phase 1 result. The `PHerc0211` values (`0.585` to `0.493`) were correct.
- The Phase 4 row of the study table mixed configurations: `w039` was without TTA (`0.709 / 0.581 / 0.603`), while `cropB` and `cropA` were with TTA. It is now split into two rows. Takeaway 4 now gives both configurations.
- The zero-shot 1× row mixed Phase 2 values (`cropB` `0.688 / 0.316`) with Phase 3 values (`w039`, `cropA` AUC `0.596`), and its `cropA` AP (`0.175`) matched neither run (`0.192` in Phase 3, `0.178` in Phase 2). It now uses the Phase 3 values throughout. Takeaway 3 used the Phase 2 `cropB` 1× value (`0.688`); it now uses `0.712`.
- Added the released model, its model card and the Lift9 comparison.
- Reports: the positive rates in `reports/SIGNAL_TEST_REPORT.md` (19.6%, 21.3%, 33.6%) are those of the 600×600 label crops; the headings now say so and add the rates on the evaluated 512×512 crops (13.1%, 27.3%, 35.0%). The Phase 2 Dice on w039 in `reports/PHASE3_REPORT.md` (0.531, 0.519) and `reports/PHASE4_REPORT.md` (0.5196) is the best over the 0.45–0.99 threshold grid used from Phase 3 on; it is now labelled, with the Phase 2 grid (0.50–0.99) values 0.522, 0.510 and 0.5101, and the "reproduce the Phase 2 report exactly" sentence in the Phase 3 report is qualified. In the Phase 4 validation table, eight means had been computed from per-crop values rounded to 3 decimals; they now use the stored values (for example Stage 1 PHerc0800 p50 0.6063 to 0.6067). No conclusion changes.

## Attribution and license

- `stos` model and checkpoint: [`ScrollPrize/stos`](https://huggingface.co/scrollprize/stos) / [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa).
- Compliance checker: [`LimeGS/ink-sdk`](https://github.com/LimeGS/ink-sdk) (`ink3d-check --strict`).
- Scroll data, segments and 2.5D ink predictions (`reader-v3`, `argus-v3`): [Vesuvius Challenge](https://scrollprize.org) open data, licensed **CC BY-NC 4.0**. None of that data, nor images or arrays derived from it, is included here.
- Code in this repository: **MIT License** (see `LICENSE`), Copyright 2026 Diego Lescano.
