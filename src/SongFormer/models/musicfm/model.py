# MIT License
#
# Copyright 2023 ByteDance Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”),
# to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
# IN THE SOFTWARE.

"""Inference-only MusicFM, adapted from minzwon/musicfm (see README.md)."""

import json
from pathlib import Path

import torch
from torch import nn
from transformers.models.wav2vec2_conformer.configuration_wav2vec2_conformer import (
    Wav2Vec2ConformerConfig,
)
from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
    Wav2Vec2ConformerEncoder,
)

from .conv import Conv2dSubsampling
from .features import MelSTFT


# These tensors belong to unused training/classification branches of the
# original MusicFM model. All remaining keys must match strictly.
UNUSED_CHECKPOINT_KEYS = {
    "linear.weight",
    "linear.bias",
    "cls_token",
    "quantizer_melspec_2048_0.random_projection",
    "quantizer_melspec_2048_0.codebook",
}


class MusicFM(nn.Module):
    """Extract 25 Hz, 1024-dimensional hidden states from 24 kHz audio."""

    def __init__(self, stat_path, model_path):
        super().__init__()
        with open(stat_path, encoding="utf-8") as f:
            self.stat = json.load(f)

        # Keep the original names and architecture for checkpoint loading.
        self.preprocessor_melspec_2048 = MelSTFT(
            n_fft=2048, hop_length=240, is_db=True
        )
        self.conv = Conv2dSubsampling(
            1, 512, 1024, strides=[2, 2], n_bands=128
        )
        config = Wav2Vec2ConformerConfig.from_json_file(
            str(Path(__file__).with_name("config.json"))
        )
        config.num_hidden_layers = 12
        config.hidden_size = 1024
        self.conformer = Wav2Vec2ConformerEncoder(config)

        # The upstream checkpoint is a trusted Lightning-style .pt file,
        # with each model key prefixed by "model.".
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        state = checkpoint["state_dict"]
        if not all(key.startswith("model.") for key in state):
            raise ValueError("Unexpected MusicFM checkpoint key prefix")
        state = {
            key[6:]: value
            for key, value in state.items()
            if key[6:] not in UNUSED_CHECKPOINT_KEYS
        }
        self.load_state_dict(state, strict=True)

    @torch.no_grad()
    def forward(self, audio, layer=10):
        # Match the original preprocessing, including the final mel frame
        # removal and the float32 frontend for half-precision input.
        features = self.preprocessor_melspec_2048.float()(audio.float())[..., :-1]
        if audio.dtype == torch.float16:
            features = features.half()
        features = (
            features - self.stat["melspec_2048_mean"]
        ) / self.stat["melspec_2048_std"]
        outputs = self.conformer(
            self.conv(features), output_hidden_states=True
        )
        return outputs.hidden_states[layer]
