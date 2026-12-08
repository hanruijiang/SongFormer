"""PyTorch SDPA and early hidden-state extraction for the HF Conformer.

Attention projection and rotary embedding follow transformers 4.51.1
(Wav2Vec2ConformerSelfAttention, Apache-2.0). No weights are changed.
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
    if self.training or output_attentions or self.position_embeddings_type == "relative":
        return Wav2Vec2ConformerSelfAttention.forward(
            self, hidden_states, attention_mask,
            relative_position_embeddings, output_attentions,
        )

    batch_size = hidden_states.shape[0]
    query_key_states = hidden_states
    if self.position_embeddings_type == "rotary":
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


def extract_conformer_hidden_state(encoder, hidden_states, layer=10):
    """Return the same hidden_states[layer] as the full eval-mode encoder."""
    depth = len(encoder.layers)
    if layer < 0:
        layer += depth + 1
    if not 0 <= layer <= depth:
        raise IndexError("Conformer hidden layer out of range")
    hidden_states = encoder.dropout(hidden_states)
    positions = None
    if encoder.embed_positions is not None:
        # HF's rotary cache is keyed by length, not dtype. A MuQ FP32
        # retry must not reuse a low-precision rotary embedding.
        cached = getattr(encoder.embed_positions, "cached_rotary_positional_embedding", None)
        if cached is not None and cached.dtype != hidden_states.dtype:
            encoder.embed_positions.cached_rotary_positional_embedding = None
        positions = encoder.embed_positions(hidden_states)
    for block in encoder.layers[:layer]:
        hidden_states = block(
            hidden_states,
            attention_mask=None,
            relative_position_embeddings=positions,
            output_attentions=False,
        )[0]
    # The full HF encoder normalizes only its last hidden state.
    return encoder.layer_norm(hidden_states) if layer == depth else hidden_states
