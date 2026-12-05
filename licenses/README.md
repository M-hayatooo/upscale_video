# Third-party licenses

`rrdbnet.py` contains the RRDBNet architecture and `srvgg.py` the SRVGGNetCompact
architecture, adapted from:

| Project | Copyright | License | File |
|---|---|---|---|
| [BasicSR](https://github.com/XPixelGroup/BasicSR) (`basicsr/archs/rrdbnet_arch.py`) | 2018-2022 BasicSR Authors | Apache License 2.0 | [BasicSR-Apache-2.0.txt](BasicSR-Apache-2.0.txt) |
| [ai-forever/Real-ESRGAN](https://github.com/ai-forever/Real-ESRGAN) (`RealESRGAN/rrdbnet_arch.py`) | 2021 Sberbank AI | BSD 3-Clause License | [ai-forever-Real-ESRGAN-BSD-3-Clause.txt](ai-forever-Real-ESRGAN-BSD-3-Clause.txt) |
| [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (`realesrgan/archs/srvgg_arch.py`, for `srvgg.py`) | 2021 Xintao Wang | BSD 3-Clause License | [xinntao-Real-ESRGAN-BSD-3-Clause.txt](xinntao-Real-ESRGAN-BSD-3-Clause.txt) |

Modifications: weight initialisation, training-only helpers and the BasicSR
registry were removed, RRDBNet's pixel unshuffle uses
`torch.nn.functional.pixel_unshuffle`, and `srvgg.py` adds `compact_config()` to
infer the constructor arguments from weights. Network structures and parameter
names are unchanged.

Model weights are not part of this repository and keep their own licenses. For
example, Ani4K v2 Compact (by Sirosky) is CC BY-NC 4.0: non-commercial use only,
with attribution.

The rest of this repository is under the MIT License in [../LICENSE](../LICENSE).
