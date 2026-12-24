# Plan for the comparison with Lift9 (fixed before any Lift9 score was seen)

Date: 2026-12-23, about 21:15 ART. English translation of the original plan; content unchanged apart from removing local details.

The only new score seen when this plan was written was a CPU sanity run of native `stos` on `test_0211_cropB` (AUC 0.7079 vs 0.7122 saved; Spearman 0.9995). No Lift9 result had been seen.

## Crops, references, masks, depth

The eight evaluation crops of Phases 3–5: `test_0139_w039`, `va_0139_w035_0`, `va_0139_w035_1`, `test_0211_cropA`, `test_0211_cropB`, `va_0800_s0_0`, `va_0800_s1_0`, `va_0800_s2_0`. They were rebuilt with `scripts/prepare_crops.py` (same coordinates, meshes, references and masks as Phase 4; the eight rebuilt references are byte-identical to the saved Phase 4 references). Evaluation on the surface d=0, inside the evaluation mask (the supervision mask on PHerc0139).

## Configurations

Our models: the saved predictions (GPU, bf16, 2026-12-20):

- A. native `stos` 1x
- B. `stos` with 2x trilinear upsampling
- C. Phase 4 Stage 2 without TTA
- D. Phase 4 Stage 2 with 4-view flip TTA

Lift9 = v8b release (`stos_9um_v8b_ema.pt`), run with `scripts/infer_surface.py`:

- L1 (PRIMARY, the recipe recommended by Lift9): native 9 µm, 256³ windows, step 128, sigma = 32 (side/8), tile validity, no TTA.
- L2 (protocol matched to ours): native, 128³, step 64, sigma = 32 (side/4, as in our Phase 3–5 code), voxel validity, no TTA.
- L3 (matched TTA): L2 + 4-view flip TTA (the same 4 views as our TTA-4). Lift9's published TTA setting is `none`; its optional TTA (d4yx/rot24/oct48) is not run.
- L4 (2x diagnostic): L2 with per-window 2x trilinear upsampling, as in our `stos` 2x. Lift9 does not upsample internally (`input_upsample=1`) and was trained on native 9 µm, so 2x is NOT its recipe; it is run only to answer whether 2x also helps Lift9. It does not replace L1.
- S1 (secondary): native `stos` with 256³ windows, step 128, sigma 32, tile validity (to see the effect of window size on `stos`).

No recipe is chosen by score: the primary comparison is L1 against A/B/C/D. L2/L3/L4/S1 are reported as secondary.

## Sanity checks

- Reproduce native `stos` and `stos` 2x with this pipeline (sigma side/4, voxel validity) and compare with the saved predictions (AUC/AP and Spearman).
- Lift9: there are no published Lift9 predictions on these crops. Indirect check: rank correlation between Lift9 and native `stos` (same backbone; if Lift9 were misoriented or misnormalised, the correlation would be low or AUC < 0.5). The limit is reported.

## Metrics

AUC and AP per crop; means over the 8 crops, the 2 crops held out for both (PHerc0211 A/B), PHerc0800 (3) and PHerc0139 (3).

Paired differences with a spatial block bootstrap over 64×64 surface pixels (8×8 blocks per crop), resampling blocks within each crop, 2,000 replicates, seed 0, percentile 95% CI. For means over several crops, each crop is resampled separately and the differences are averaged. "Within noise" = CI that includes 0.
