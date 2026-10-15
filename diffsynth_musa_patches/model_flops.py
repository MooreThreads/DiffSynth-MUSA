"""Per-device FLOPs estimates for supported diffusion models.

Training runners own runtime shape collection and timing. This module owns the
model-specific formulas so different runners cannot silently drift apart.
"""

from math import prod

from torch import nn

# Just for s5000: According to the actual number of MP
BF16_PEAK_TFLOPS_PER_DEVICE = 500.0 * 60 / 64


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


def wan_text_encoder_flops(text_encoder, batch_size, sequence_length):
    """Forward FLOPs for the frozen Wan UMT5 encoder at the trimmed token length.

    Count Q/K/V/output projections, both attention matrix products, and the
    gated feed-forward projections. Embeddings, norms and elementwise ops are
    deliberately outside the same matmul/conv FLOPs convention as the DiT.
    """
    batch_size, sequence_length = int(batch_size), int(sequence_length)
    if batch_size <= 0 or sequence_length <= 0:
        raise ValueError("Text encoder batch size and sequence length must be positive")
    dim = int(text_encoder.dim)
    dim_attn = int(text_encoder.dim_attn)
    dim_ffn = int(text_encoder.dim_ffn)
    num_layers = len(text_encoder.blocks)
    per_layer = (
        8 * batch_size * sequence_length * dim * dim_attn
        + 4 * batch_size * sequence_length * sequence_length * dim_attn
        + 6 * batch_size * sequence_length * dim * dim_ffn
    )
    return num_layers * per_layer


def _conv_flops(conv, batch_size, shape, extra_padding=(0, 0, 0), cached_frames=0):
    """Return convolution FLOPs and output (T, H, W) without running a kernel."""
    t, h, w = shape
    if isinstance(conv, nn.Conv3d):
        kernel, stride, dilation = conv.kernel_size, conv.stride, conv.dilation
        if hasattr(conv, "_padding"):  # Wan CausalConv3d pads explicitly.
            p = conv._padding
            padding = (p[4] + p[5], p[2] + p[3], p[0] + p[1])
        else:
            padding = tuple(2 * value for value in conv.padding)
        padding = tuple(a + b for a, b in zip(padding, extra_padding))
        # A cached temporal prefix substitutes for the same amount of padding.
        padded_t = t + max(cached_frames, padding[0])
        out_t = (padded_t - dilation[0] * (kernel[0] - 1) - 1) // stride[0] + 1
        out_h = (h + padding[1] - dilation[1] * (kernel[1] - 1) - 1) // stride[1] + 1
        out_w = (w + padding[2] - dilation[2] * (kernel[2] - 1) - 1) // stride[2] + 1
    elif isinstance(conv, nn.Conv2d):
        kernel, stride, dilation = conv.kernel_size, conv.stride, conv.dilation
        padding = tuple(2 * value for value in conv.padding)
        out_t = t
        out_h = (h + padding[0] + extra_padding[1] - dilation[0] * (kernel[0] - 1) - 1) // stride[0] + 1
        out_w = (w + padding[1] + extra_padding[2] - dilation[1] * (kernel[1] - 1) - 1) // stride[1] + 1
    else:
        raise TypeError(f"Expected Conv2d/Conv3d, got {type(conv).__name__}")
    if min(out_t, out_h, out_w) <= 0:
        raise ValueError(f"Invalid VAE convolution output shape: {(out_t, out_h, out_w)}")
    flops = (2 * batch_size * out_t * out_h * out_w * conv.out_channels
             * (conv.in_channels // conv.groups) * prod(kernel))
    return flops, (out_t, out_h, out_w)


def _wan_vae_encoder_layer_flops(layer, batch_size, shape, first_chunk):
    """Propagate one Wan VAE encoder layer's shape and count its matmul FLOPs."""
    if isinstance(layer, (nn.Identity, nn.SiLU, nn.Dropout)) or type(layer).__name__ == "RMS_norm":
        return 0, shape
    if isinstance(layer, (nn.Conv2d, nn.Conv3d)):
        return _conv_flops(layer, batch_size, shape)
    if hasattr(layer, "residual") and hasattr(layer, "shortcut"):
        shortcut = layer.shortcut
        flops = 0
        if isinstance(shortcut, nn.Conv3d):
            flops, _ = _conv_flops(shortcut, batch_size, shape)
        for sublayer in layer.residual:
            if isinstance(sublayer, nn.Conv3d):
                cost, shape = _conv_flops(sublayer, batch_size, shape)
                flops += cost
        return flops, shape
    if hasattr(layer, "to_qkv") and hasattr(layer, "proj"):
        t, h, w = shape
        qkv, _ = _conv_flops(layer.to_qkv, batch_size, shape)
        projection, _ = _conv_flops(layer.proj, batch_size, shape)
        attention = 4 * batch_size * t * (h * w) ** 2 * int(layer.dim)
        return qkv + attention + projection, shape
    if hasattr(layer, "mode") and hasattr(layer, "resample"):
        if layer.mode == "none":
            return 0, shape
        if layer.mode not in ("downsample2d", "downsample3d"):
            raise ValueError(f"Unsupported VAE encoder resampling mode: {layer.mode}")
        # ZeroPad2d adds one row/column before the strided spatial convolution.
        flops, shape = _conv_flops(
            layer.resample[-1], batch_size, shape, extra_padding=(0, 1, 1)
        )
        if layer.mode == "downsample3d" and not first_chunk:
            # The temporal convolution sees the previous chunk's last frame.
            cost, shape = _conv_flops(
                layer.time_conv, batch_size, shape, cached_frames=1
            )
            flops += cost
        return flops, shape
    if hasattr(layer, "downsamples") and hasattr(layer, "avg_shortcut"):
        flops = 0
        for sublayer in layer.downsamples:
            cost, shape = _wan_vae_encoder_layer_flops(
                sublayer, batch_size, shape, first_chunk
            )
            flops += cost
        return flops, shape
    raise TypeError(f"Unsupported Wan VAE encoder layer: {type(layer).__name__}")


def wan_vae_encode_flops(vae, batch_size, num_frames, height, width):
    """Forward FLOPs of the frozen, untiled Wan VAE encode actually used in training.

    Mirror Wan's first-frame-then-four-frame chunking and count encoder Conv2d,
    CausalConv3d, attention matrix products, and final latent projection. This
    supports both the regular Wan VAE and the patchified Wan VAE 3.8 encoder.
    """
    batch_size, num_frames, height, width = map(
        int, (batch_size, num_frames, height, width)
    )
    if min(batch_size, num_frames, height, width) <= 0:
        raise ValueError("VAE batch size, frames, height and width must be positive")
    encoder = vae.model.encoder
    patch_size = 2 if encoder.conv1.in_channels == 12 else 1
    if encoder.conv1.in_channels != 3 * patch_size * patch_size:
        raise ValueError("Unsupported Wan VAE encoder input channels")
    if height % patch_size or width % patch_size:
        raise ValueError("VAE input height and width must be divisible by patch size")
    chunk_lengths = [1] + [min(4, num_frames - start) for start in range(1, num_frames, 4)]
    flops = 0
    latent_shape = None
    for chunk_index, chunk_frames in enumerate(chunk_lengths):
        shape = (chunk_frames, height // patch_size, width // patch_size)
        first_chunk = chunk_index == 0
        for layer in (encoder.conv1, *encoder.downsamples, *encoder.middle, *encoder.head):
            cost, shape = _wan_vae_encoder_layer_flops(
                layer, batch_size, shape, first_chunk
            )
            flops += cost
        if latent_shape is None:
            latent_shape = shape
        elif latent_shape[1:] != shape[1:]:
            raise RuntimeError("VAE chunks yielded different latent spatial shapes")
        else:
            latent_shape = (latent_shape[0] + shape[0], *shape[1:])
    final_projection, _ = _conv_flops(vae.model.conv1, batch_size, latent_shape)
    return flops + final_projection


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
