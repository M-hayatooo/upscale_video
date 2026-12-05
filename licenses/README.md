# Third-party licenses

`rrdbnet.py` contains the RRDBNet architecture adapted from:

| Project | Copyright | License | File |
|---|---|---|---|
| [BasicSR](https://github.com/XPixelGroup/BasicSR) (`basicsr/archs/rrdbnet_arch.py`) | 2018-2022 BasicSR Authors | Apache License 2.0 | [BasicSR-Apache-2.0.txt](BasicSR-Apache-2.0.txt) |
| [ai-forever/Real-ESRGAN](https://github.com/ai-forever/Real-ESRGAN) (`RealESRGAN/rrdbnet_arch.py`) | 2021 Sberbank AI | BSD 3-Clause License | [ai-forever-Real-ESRGAN-BSD-3-Clause.txt](ai-forever-Real-ESRGAN-BSD-3-Clause.txt) |

Modifications: weight initialisation and training-only helpers were removed, and
pixel unshuffle uses `torch.nn.functional.pixel_unshuffle`. The network structure
and parameter names are unchanged.

The rest of this repository is under the MIT License in [../LICENSE](../LICENSE).
