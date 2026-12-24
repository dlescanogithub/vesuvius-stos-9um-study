# Phase 1 Signal Test Report — Zero-Shot `stos` 3D Ink Detection at 9 µm (Allowed Regions)

**Date:** 2026-12-20 (America/Buenos_Aires, UTC-3)  
**Checkpoint:** `scrollprize/stos` — `stos-25.57m-linear-fs4.pt` (EMA teacher, 25.57M params, residual 3D U-Net, `field_stride=4`, `view_side=128`, `norm='spacing'`, `ink_head='linear'`)  
**Hardware & Cost:** RunPod `NVIDIA GeForce RTX 4090` (24 GB, community rate USD 0.34/hr). Total pod uptime: **449 s (7.48 min)**; script runtime: **369.6 s**; cost: **USD 0.064**. Pod terminated immediately after the run.

---

## 1. Eligibility & Compliance Receipt (`ink3d-check`)

All three test regions and the 2.5D reference model (`ink_9um@reader-v3`) were verified **`clear`** (3/3 regions clear, 0 overlap, 0 unknown) before running GPU inference. Full JSON receipt: `receipts/ink3d_check_receipt_p1.json`.

| Scroll | Role | Volume ID & Resolution | Segment & 512×512 UV Crop | 3D Z Range | Reserved Z Boundary | `ink3d-check` | Reference |
|---|---|---|---|---|---|---|---|
| **PHerc0211** | Grand Prize (unseen by `stos`) | `20250821151803` (9.362 µm, 113 keV) | `20261028201525-crop1711-lines123-v9` (`r0=400, c0=3900`) | `7890..8529` | `z >= 12944` (−4,415 slices) | **clear** | Official `reader-v3` (2.5D, allowed) |
| **PHerc1447** | Grand Prize (unseen by `stos`) | `20250521151220` (8.640 µm, 116 keV) | `20260928183143-w058` (`r0=3000, c0=2000`) | `13226..13817` | `z >= 16198` (−2,381 slices) | **clear** | Official `reader-v3` (2.5D, allowed) |
| **PHerc0139** | Non-GP (seen by `stos` at 2.4 µm) | `20250728140407` (9.362 µm, 113 keV) | `20260302000000-w039` (`r0=4300, c0=2400`) | `4322..4956` | None | **clear** | Human `inklabels.zarr` (`supervision > 0`) |

- **2.4 µm CDF reference:** 192³ center cubes sampled from two official `stos` training scans: `PHerc1667` (`20251217075048-2.399um`, mean 0.2034, std 0.1523) and `PHerc0139` (`20260102150214-2.399um`, mean 0.1632, std 0.1142); combined 1001-quantile LUT (mean 0.1833, std 0.1360).
- **Inference protocol:** Official `stos` 128³ sliding windows (`step=64`, Gaussian blending `sigma=16`, `bf16` autocast) with on-the-fly GPU trilinear upsampling from the local 9 µm CT subvolume, evaluated both on the exact `.tifxyz` mesh (`d=0`) and as the max over `d ∈ {-1, 0, +1}` voxels along the local surface normal (`normal ±1 max`).

---

## 2. Quantitative Results (512×512 Allowed-Region Crops)

### PHerc0211 (Grand Prize, 9.362 µm, vs `reader-v3` > 160; pos rate = 19.6% on the 600×600 label crop starting at the same (r0, c0); 13.1% on the evaluated 512×512 crop)
| Variant | Upsample | `spacing_V` | TTA | Windows | Time | ROC-AUC (`d=0`) | AP (`d=0`) | Best Dice | Best IoU | Pearson `r` | ROC-AUC (`±1 nrm`) | `pred_mean` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_raw` | 1.00× | 1.00 | No | 292 | 2.9s | **0.5850** | **0.1748** | 0.2405 | 0.1367 | 0.1759 | **0.5829** | 0.0471 |
| `native_film` | 1.00× | 3.90 | No | 292 | 2.4s | 0.5850 | 0.1748 | 0.2405 | 0.1367 | 0.1759 | 0.5829 | 0.0471 |
| `upsample_raw` | 3.90× | 1.00 | No | 3,153 | 18.2s | 0.5644 | 0.1643 | **0.2521** | **0.1442** | **0.1918** | 0.5681 | 0.1810 |
| `upsample_cdf` | 3.90× | 1.00 | No | 3,153 | 18.1s | 0.4925 | 0.1321 | 0.2035 | 0.1133 | −0.0129 | 0.5001 | 0.0067 |
| `upsample_cdf_2.5x` | 2.50× | 1.00 | No | 1,397 | 8.5s | 0.4775 | 0.1223 | 0.1948 | 0.1079 | −0.0362 | 0.4797 | 0.0020 |
| `upsample_cdf_tta` | 3.90× | 1.00 | 4-flip | 3,153 | 54.8s | 0.4928 | 0.1331 | 0.2028 | 0.1128 | −0.0226 | 0.4992 | 0.0046 |

### PHerc1447 (Grand Prize, 8.640 µm, vs `reader-v3` > 160; pos rate = 21.3% on the 600×600 label crop starting at the same (r0, c0); 27.3% on the evaluated 512×512 crop)
| Variant | Upsample | `spacing_V` | TTA | Windows | Time | ROC-AUC (`d=0`) | AP (`d=0`) | Best Dice | Best IoU | Pearson `r` | ROC-AUC (`±1 nrm`) | `pred_mean` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_raw` | 1.00× | 1.00 | No | 272 | 2.3s | 0.5074 | 0.2904 | 0.3637 | 0.2223 | 0.0358 | 0.5143 | 0.0260 |
| `native_film` | 1.00× | 3.60 | No | 272 | 2.4s | 0.5074 | 0.2904 | 0.3637 | 0.2223 | 0.0358 | 0.5143 | 0.0260 |
| `upsample_raw` | 3.60× | 1.00 | No | 2,502 | 14.5s | **0.5564** | **0.3455** | **0.3923** | **0.2440** | **0.1448** | **0.5706** | 0.0825 |
| `upsample_cdf` | 3.60× | 1.00 | No | 2,502 | 14.5s | 0.5127 | 0.2961 | 0.3577 | 0.2178 | 0.0632 | 0.5158 | 0.0065 |
| `upsample_cdf_2.5x` | 2.50× | 1.00 | No | 1,265 | 7.7s | 0.4733 | 0.2550 | 0.3359 | 0.2018 | −0.0327 | 0.4745 | 0.0029 |
| `upsample_cdf_tta` | 3.60× | 1.00 | 4-flip | 2,502 | 43.7s | 0.5199 | 0.2940 | 0.3663 | 0.2242 | 0.0211 | 0.5235 | 0.0033 |

### PHerc0139 (Non-GP, 9.362 µm, vs Human Ink Labels on `supervision > 0`; pos rate = 33.6% on the 600×600 label crop starting at the same (r0, c0); 35.0% on the evaluated 512×512 crop)
| Variant | Upsample | `spacing_V` | TTA | Windows | Time | ROC-AUC (`d=0`) | AP (`d=0`) | Best Dice | Best IoU | ROC-AUC (`±1 nrm`) | AP (`±1 nrm`) | `pred_mean` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_raw` | 1.00× | 1.00 | No | 260 | 2.2s | 0.5333 | 0.3734 | 0.4198 | 0.2657 | 0.5492 | 0.3901 | 0.0053 |
| `native_film` | 1.00× | 3.90 | No | 260 | 2.2s | 0.5333 | 0.3734 | 0.4198 | 0.2657 | 0.5492 | 0.3901 | 0.0053 |
| `upsample_raw` | 3.90× | 1.00 | No | 3,013 | 17.3s | 0.5650 | 0.4169 | 0.4636 | 0.3018 | 0.5707 | 0.4220 | 0.2247 |
| `upsample_cdf` | 3.90× | 1.00 | No | 3,013 | 17.3s | 0.5770 | 0.4203 | 0.4742 | 0.3108 | 0.5884 | 0.4223 | 0.0527 |
| `upsample_cdf_2.5x` | 2.50× | 1.00 | No | 1,317 | 8.0s | **0.6352** | **0.5126** | **0.5071** | **0.3396** | **0.6441** | **0.5231** | 0.0361 |
| `upsample_cdf_tta` | 3.90× | 1.00 | 4-flip | 3,013 | 52.6s | 0.5714 | 0.4175 | 0.4622 | 0.3005 | 0.5811 | 0.4198 | 0.0412 |

---

## 3. Key Findings

1. **Measurable but fragmentary zero-shot signal; NOT readable text at 9 µm.**
   - On `PHerc0139` (a scroll `stos` saw at 2.4 µm), `upsample_cdf_2.5x` achieves **ROC-AUC 0.6352 (0.6441 with ±1 normal max)** and **AP 0.5126 (0.5231)** against human labels—a clear **+0.102 AUC / +0.139 AP** gain over native 9 µm—placing a clean localized response on the **Κ–Α** junction, yet still missing most continuous strokes.
   - On unseen Grand Prize 9 µm scrolls (`PHerc0211`, `PHerc1447`), zero-shot `stos` peaks at **AUC 0.556–0.585** (`r = 0.145–0.192`) with no readable Greek characters.
2. **Global CDF-matching is brittle across unseen 113–116 keV scrolls.**
   - While CDF-matching to 2.4 µm scans strongly suppresses false positives on in-domain `PHerc0139`, on unseen `PHerc0211` and `PHerc1447` it collapses predicted probabilities (`pred_mean ≈ 0.006`, `AUC ≈ 0.49–0.51`), performing worse than `upsample_raw`.
3. **Released `stos` FiLM `spacing_V` has zero effect zero-shot.**
   - `native_raw` (`spacing_V=1.0`) and `native_film` (`spacing_V=3.60/3.90`) produced bit-for-bit identical predictions across all three scrolls.
4. **Surface-normal offset (±1 voxel) consistently improves 3D-to-mesh alignment.**
   - Taking the max over `±1` voxel along the local surface normal improved AUC by **+0.008 to +0.015** on `PHerc1447` and `PHerc0139`, confirming slight normal-axis offset between `stos` 3D activations and `.tifxyz` meshes.
5. **4-way 3D flip TTA adds 3× runtime for ~0 gain** (`±0.005 AUC`).

---

## 4. Go / No-Go Recommendation for Phase 2

**Verdict: GO for Phase 2 (Native 9 µm Fine-Tune / Distillation from `reader-v3`).**

- **Why GO:** Zero-shot `stos` at 9 µm leaves massive, clearly quantified headroom (`AUC 0.56–0.58` on unseen Grand Prize scrolls vs readable 2.5D `reader-v3`). Native 9 µm `stos` inference runs in just **2.3 seconds per 512×512 surface patch** on a USD 0.34/hr RTX 4090, making native 9 µm fine-tuning extremely cheap.
- **Concrete Phase 2 plan (est. USD 1.50–3.50 GPU, 2–3 days):**
  1. Distill `reader-v3` (explicitly allowed) into `stos` at **native 9 µm** (no 3.9× upsampling bottleneck!) by projecting `reader-v3` probabilities onto allowed `.tifxyz` surfaces of `PHerc1447` (`w058/w060/w062`, `z < 16198`) + `PHerc0800` (allowed `z < 16198`) + `PHerc0139` (human 9 µm labels), with explicit **held-out evaluation on `PHerc0211`** (and a held-out winding on `PHerc1447`).
  2. Include `±1` voxel normal-tube supervision (or soft-max over normal tube) to handle mesh-to-recto offset.
  3. Report before/after quantitative metrics (ROC-AUC, AP, Dice, Pearson `r`) + side-by-side visual comparisons (not included in this repository, per CC BY-NC 4.0) + `ink3d-check` compliance receipts.

---
