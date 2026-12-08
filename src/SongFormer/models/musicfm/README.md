# Vendored MusicFM inference

Adapted from [minzwon/musicfm](https://github.com/minzwon/musicfm/tree/b83ebedb401bcef639b26b05c0c8bee1dc2dfe71)
(commit `b83ebedb401bcef639b26b05c0c8bee1dc2dfe71`). Original MusicFM code is copyright 2023 ByteDance Inc.
and licensed under MIT; original notices are preserved in the source files.
The upstream license text is retained in LICENSE.

Only the 24 kHz mel frontend, normalization, convolutional subsampling and
12-layer Conformer hidden-state extraction are retained. Training targets,
quantization, prediction head, classification token and custom Flash
Conformer are removed. The original MSD checkpoint is loaded with an explicit
allowlist of discarded tensors and strict checking of all retained tensors.

`config.json` is copied from
[facebook/wav2vec2-conformer-rope-large-960h-ft](https://huggingface.co/facebook/wav2vec2-conformer-rope-large-960h-ft/blob/6b36ef01c6443c67ae7ed0822876d091ab50e4aa/config.json)
(Apache-2.0; revision `6b36ef01c6443c67ae7ed0822876d091ab50e4aa`).
The encoder depth is overridden to 12, exactly as in upstream MusicFM.
The Apache-2.0 license text is also included in LICENSE.

Weights remain external downloads from minzwon/MusicFM.
