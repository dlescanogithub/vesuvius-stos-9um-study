# Model card: stos fine-tuned for 9 µm ink detection (Phase 4 Stage 2)

## Model details

- **Name:** `stos_9um_p4_stage2_inference.pt`
- **What it is:** the public 3D ink model `stos` (`scrollprize/stos`, `stos-25.57m-linear-fs4.pt`, trained at 2.4 µm), fine-tuned in this study to detect ink in ~9 µm CT scans. Same architecture as `stos` (residual 3D U-Net, 25.57M parameters).
- **Input:** ~9 µm CT around a papyrus surface (tifxyz). The inference code upsamples the CT 2x internally (trilinear, about 4.5 µm) and runs 128³ sliding windows.
- **Output:** ink probability on the surface at the segment's native resolution.
- **File:** 102,398,634 bytes; sha256 `13ed91193161648d4d3b1060a7d09ea262eb55ff72b02892acb996a8b5118cdd`. It contains the model settings, the EMA weights and the training step; no optimiser state.
- **Code:** `infer_9um.py` in this repository (see the README for usage). It needs Python >= 3.12 and accepts a public OME-Zarr URL, a local zarr folder (v2 or v3) or a local `.npy` volume, plus a tifxyz folder or URL. It was tested on CPU only; GPU runs through `infer_9um.py` have not been tested.
- **CPU time and memory:** depend on the machine. A 128x128 crop takes about 74-79 s with 2 threads and about 1.5 GB. A 512x512 crop without TTA took 273 s with 6 threads and about 2.5 GB (w039), up to 630 s on a shared machine; w039 with TTA took 1909 s.
- **Author:** Diego Lescano.

## Training

- **Stage:** Phase 4, Stage 2 of this study (`scripts/train_distill_9um_p4.py`, report `reports/PHASE4_REPORT.md`). Stage 2 starts from the best Stage 1 checkpoint and trains 700 more steps; the checkpoint used is the last step (700), which was also the best on validation.
- **Training crops:** 32 crops from PHerc1447, PHerc0841 and PHerc0139 (segments w040, w041, w044).
- **Targets:** on the PHerc1447 and PHerc0841 crops, a consensus of the 2.5D models `reader-v3` and `argus-v3` (both > 155), keeping only confident ink and confident background and masking the uncertain pixels. On the PHerc0139 crops, public human ink labels.
- **Validation (model selection):** 5 crops, 3 from PHerc0800 and 2 from PHerc0139 w035.
- **Held out from training and selection:** PHerc0139 w039 (human labels) and PHerc0211 cropA and cropB (`reader-v3` reference).

## Eligibility checks (`ink3d-check --strict`)

The receipts in `receipts/` are the output of `ink-sdk ink3d-check --strict`. What they say:

| Receipt | Regions | Result | Teacher profiles |
|---|---|---|---|
| `ink3d_check_receipt_p1.json` | 3 | 3 clear, 0 overlap, 0 unknown | `reader-v3`: clear |
| `ink3d_check_receipt_p2.json` | 15 | 15 clear, 0 overlap, 0 unknown | `reader-v3`: clear |
| `ink3d_check_receipt_p3_p4.json` | 40 (32 train, 5 validation, 3 test) | 40 clear, 0 overlap, 0 unknown | `reader-v3`: clear; `argus-v3`: clear |
| `ink3d_check_receipt_p5.json` | 54 | 54 clear, 0 overlap, 0 unknown | (no profile section) |

The receipt limits, as written in the receipts: the reserved start is floor(2·Z/3) of the listed volume's level-0 z size, a conservative reading, and the organisers' boundary is authoritative; another scan of the same physical region is only checked through a published catalog registration; regions are compared by z only; profile checks rely on published training lists, and "clear" means no Grand Prize scroll (or no reserved z-range) in the documented data, not an audit of the weights. One provenance string in `ink3d_check_receipt_p3_p4.json` (the `argus-v3` profile) had a scroll name redacted.

## Evaluation

Surface d=0, ROC-AUC / AP. One configuration throughout: Phase 4 Stage 2 **with 4-view flip TTA**.

| Model | PHerc0139 w039 (human labels) | PHerc0211 cropB (reader-v3) | PHerc0211 cropA (reader-v3) | Mean, 8 evaluation crops |
|---|---|---|---|---|
| original `stos`, native 9 µm | 0.532 / 0.410 | 0.712 / 0.282 | 0.596 / 0.192 | 0.533 / 0.237 |
| original `stos`, 2x, no training | 0.677 / 0.578 | 0.718 / 0.348 | 0.548 / 0.141 | 0.631 / 0.326 |
| **this model, with TTA** | **0.702 / 0.580** | **0.799 / 0.429** | **0.581 / 0.181** | **0.690 / 0.374** |
| this model, without TTA | 0.709 / 0.581 | 0.777 / 0.418 | 0.565 / 0.169 | 0.676 / 0.363 |

The 8 evaluation crops are the 3 held-out crops plus the 5 validation crops (3 PHerc0800, 2 PHerc0139 w035). Sources: `results/metrics_p3.json`, `results/metrics_p4.json`, `comparison_lift9/results_gpu.json`.

Without TTA and with TTA, this model has higher AUC than `stos` with 2x on all three held-out crops. On the human labels of w039 the gain over 2x alone is small (0.677 to 0.702 with TTA, 0.709 without) and AP is almost unchanged (0.578 to 0.580).

A comparison with Lift9, independent public work on the same problem, is in `comparison_lift9/`.

On CPU, `infer_9um.py` reproduces the saved study maps for PHerc0139 w039 and PHerc0211 cropB (with and without TTA) and PHerc0211 cropA (without TTA): Spearman correlation with the saved map of at least 0.9997, and AUC and AP within about 0.001 of the saved values.

## Limitations

- **No new letters are readable.** The `ΚΑ` strokes on PHerc0139 w039 are not readable in this model's output.
- **High background.** The median predicted value over each crop is about 0.60 (0.596 on w039, 0.600 on cropB, 0.628 on cropA, with TTA), against 0.003 to 0.015 for `stos` with 2x. The maps look greyer, and a fixed threshold will not transfer from `stos`.
- **References.** The PHerc0211 and PHerc0800 references are outputs of 2.5D models, not human labels. The PHerc0211 reference comes from `reader-v3`, which is also one of the teachers, so gains there partly measure agreement with that teacher.
- **Small tests.** Eight small crops; small differences can be noise. Results vary by crop: on PHerc0211 cropA, `stos` without upsampling scores higher (0.596) than this model (0.581 with TTA).
- **Scrolls.** Trained and tested only on the scrolls listed above. Behaviour on other scrolls or resolutions is not known.

## Intended use

Research on ink detection in ~9 µm Vesuvius Challenge scans, as a starting point to compare against or build on. Not intended for commercial use (see licence), and not a replacement for human reading of the outputs.

## Licence

- **Weights:** recommended licence CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/). The base `stos` model and the teacher models are MIT-licensed, but the training data (scroll scans, segments, 2.5D predictions and labels) is CC BY-NC 4.0 (https://scrollprize.org/data), so the weights are released under the more restrictive licence of the data. See [WEIGHTS_LICENSE.md](WEIGHTS_LICENSE.md).
- **Code in this repository:** MIT (see `LICENSE`). Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
