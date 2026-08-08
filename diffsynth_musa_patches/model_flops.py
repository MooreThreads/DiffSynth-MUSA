"""Per-device training FLOPs estimates for supported diffusion models.

Training runners own runtime shape collection and timing. This module owns the
model-specific formulas so different runners cannot silently drift apart.
"""

BF16_PEAK_TFLOPS_PER_DEVICE = 500.0


def wan_dit_flops(
    batch_size,
    sequence_length,
    context_length,
    hidden_size=5120,
    ffn_dim=13824,
    num_layers=40,
    factor=3,
):
    """Return Wan DiT forward/backward FLOPs for one micro-step on one device."""

    flops_per_layer = (
        12 * batch_size * sequence_length * hidden_size * hidden_size
        + 4 * batch_size * context_length * hidden_size * hidden_size
        + 4 * batch_size * sequence_length * sequence_length * hidden_size
        + 4 * batch_size * sequence_length * context_length * hidden_size
        + 4 * batch_size * sequence_length * ffn_dim * hidden_size
    )
    return factor * num_layers * flops_per_layer


def minimax_h3_dit_flops(
    sequence_length,
    hidden_size,
    ffn_hidden_size,
    num_layers,
    factor=3,
):
    """Return MiniMax-H3 DiT forward/backward FLOPs for one device.

    ``sequence_length`` is the runtime packed length containing video, audio,
    text, conditioning, and alignment tokens. Each main block has Q/K/V/output
    projections, full self-attention, and a SwiGLU MLP.
    """

    sequence_length = int(sequence_length)
    flops_per_layer = (
        8 * sequence_length * hidden_size * hidden_size
        + 4 * sequence_length * sequence_length * hidden_size
        + 6 * sequence_length * ffn_hidden_size * hidden_size
    )
    return factor * num_layers * flops_per_layer
