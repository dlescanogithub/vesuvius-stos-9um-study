# Third-party notices

The code in this repository is released under the MIT License (see `LICENSE`), Copyright 2026 Diego Lescano. It includes or builds on the third-party work listed below.

## stos model definition (`stos_model.py`)

`stos_model.py` is the `stos` model definition from [ScrollPrize/villa](https://github.com/ScrollPrize/villa) (`vesuvius/src/vesuvius/ink_detection/stos/model.py`), included unchanged. It is licensed under the MIT License:

```
MIT License

Copyright (c) 2024 Vesuvius Challenge

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Pretrained stos checkpoint

The released weights are a fine-tune of the public `stos` checkpoint `stos-25.57m-linear-fs4.pt` from [scrollprize/stos](https://huggingface.co/scrollprize/stos) (MIT License, Vesuvius Challenge).

## Teacher models: reader-v3 and argus-v3

The fine-tuning used 2.5D ink predictions from the `reader-v3` and `argus-v3` models as teacher targets on some training crops, and `reader-v3` predictions as the reference on the `PHerc0211` test crops. These predictions are part of the [Vesuvius Challenge open data](https://scrollprize.org/data), which is licensed CC BY-NC 4.0. No teacher predictions, scroll data or arrays derived from them are included in this repository.

## Data

Scroll scans, segments, surface meshes (`.tifxyz`) and labels used in the study come from the [Vesuvius Challenge open data](https://scrollprize.org/data) (CC BY-NC 4.0) and are not included here.

## Compliance checker

The eligibility checks used [`ink3d-check`](https://github.com/LimeGS/ink-sdk) from `LimeGS/ink-sdk`. It is not included in this repository.
