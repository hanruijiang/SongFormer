"""SDPA and layer-10 feature extraction for the Conformer encoders.

Attention code adapted from Hugging Face Transformers (Apache-2.0).
See THIRD_PARTY_LICENSES.md at the repository root.
"""

from types import MethodType

import torch.nn.functional as F
from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
    Wav2Vec2ConformerSelfAttention,
)


def sdpa_forward(
    self, hidden_states, attention_mask=None,
    relative_position_embeddings=None, output_attentions=False,
):
    batch_size = hidden_states.shape[0]
    query_key_states = self._apply_rotary_embedding(
        hidden_states, relative_position_embeddings
    )

    def project(projection, states):
        return projection(states).view(
            batch_size, -1, self.num_heads, self.head_size
        ).transpose(1, 2)

    query = project(self.linear_q, query_key_states)
    key = project(self.linear_k, query_key_states)
    value = project(self.linear_v, hidden_states)
    out = F.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask,
        dropout_p=0.0, is_causal=False,
    )
    out = out.transpose(1, 2).reshape(
        batch_size, -1, self.num_heads * self.head_size
    )
    return self.linear_out(out), None


def enable_conformer_sdpa(encoder):
    for module in encoder.modules():
        if isinstance(module, Wav2Vec2ConformerSelfAttention):
            module.forward = MethodType(sdpa_forward, module)


SSL_HIDDEN_LAYER = 10


def truncate_conformer(encoder):
    """Keep the layers used by SongFormer after loading the checkpoint."""
    encoder.layers = encoder.layers[:SSL_HIDDEN_LAYER]


def extract_conformer_hidden_state(encoder, hidden_states):
    """Return hidden_states[10] without the final encoder normalization."""
    hidden_states = encoder.dropout(hidden_states)
    positions = None
    if encoder.embed_positions is not None:
        # Recompute the rotary cache when switching precision.
        cached = getattr(encoder.embed_positions, "cached_rotary_positional_embedding", None)
        if cached is not None and cached.dtype != hidden_states.dtype:
            encoder.embed_positions.cached_rotary_positional_embedding = None
        positions = encoder.embed_positions(hidden_states)
    for block in encoder.layers:
        hidden_states = block(
            hidden_states,
            attention_mask=None,
            relative_position_embeddings=positions,
            output_attentions=False,
        )[0]
    return hidden_states
