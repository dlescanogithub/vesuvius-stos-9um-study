# Licence of the released weights

**File:** `stos_9um_p4_stage2_inference.pt` (102,398,634 bytes, sha256 `13ed91193161648d4d3b1060a7d09ea262eb55ff72b02892acb996a8b5118cdd`)

**Licence:** [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/)

**Attribution:** "stos 9 µm fine-tune (Phase 4 Stage 2)" by Diego Lescano, fine-tuned from the public `stos` model of the Vesuvius Challenge, trained on [Vesuvius Challenge open data](https://scrollprize.org/data).

## Why CC BY-NC 4.0

The base `stos` model is MIT-licensed, but the data used to fine-tune it (scroll scans, segments, 2.5D ink predictions from `reader-v3` and `argus-v3`, and human labels) comes from the Vesuvius Challenge open data, which is CC BY-NC 4.0. The weights are therefore released under the same licence as that data. Under CC BY-NC 4.0 you may share and adapt the weights for non-commercial purposes, as long as you give attribution, link to the licence and say if you changed them.

## Code stays MIT

This licence applies to the weights file only. The code in this repository, including `infer_9um.py` and `stos_model.py`, stays under the MIT License (see `LICENSE`).

## Upstream credits

- `stos` model and pretrained checkpoint: [ScrollPrize/stos](https://huggingface.co/scrollprize/stos) and [ScrollPrize/villa](https://github.com/ScrollPrize/villa), MIT License, Copyright (c) 2024 Vesuvius Challenge. `stos_model.py` is the villa model definition, included unchanged (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- `reader-v3` and `argus-v3` 2.5D ink predictions, used as teacher targets and as references: [Vesuvius Challenge open data](https://scrollprize.org/data), CC BY-NC 4.0.
