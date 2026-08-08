"""MiniMax H3 attention optimizations kept outside the installed DiffSynth tree."""

from __future__ import annotations

import torch
from flash_attn import flash_attn_varlen_func
from diffsynth.models import minimax_h3_dit as _h3_dit


def _flash_varlen_attention(q, k, v, cu_seqlens, max_seqlen, softmax_scale):
    """Run all packed sequences in one non-causal FlashAttention launch."""
    if max_seqlen is None:
        raise ValueError("max_seqlen is required for MiniMax H3 varlen attention")
    if cu_seqlens.dtype != torch.int32:
        raise TypeError(f"cu_seqlens must have dtype torch.int32, got {cu_seqlens.dtype}")
    if cu_seqlens.device != q.device:
        raise ValueError(
            f"cu_seqlens must be on {q.device}, got {cu_seqlens.device}"
        )

    max_seqlen = int(max_seqlen)
    if q.device.type == "musa":
        # The installed flash_attn_2_musa binding creates an incompatible
        # muDNN handle for varlen calls. Torch-MUSA's native dispatcher reaches
        # the same true muDNN varlen kernel and has a working autograd path.
        return torch.ops.aten._flash_attention_forward(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            0.0,
            False,
            False,
            scale=softmax_scale,
        )[0]

    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        dropout_p=0.0,
        softmax_scale=softmax_scale,
        causal=False,
    )


def _minimax_h3_attention_forward(
    self, x, *, rope_freqs, cu_seqlens, max_seqlen=None
):
    # Keep the projection, QK normalization, and RoPE order identical to the
    # DiffSynth 2.1.0 implementation. Only the segmented attention call changes.
    total = x.shape[0]
    qkv = self.qkv_proj(x)
    qkv = qkv.view(total, self.num_heads, 3, self.head_dim)
    q = self.q_norm(qkv[:, :, 0, :])
    k = self.k_norm(qkv[:, :, 1, :])
    v = qkv[:, :, 2, :]
    if rope_freqs is not None:
        q = _h3_dit._apply_rope(q, rope_freqs)
        k = _h3_dit._apply_rope(k, rope_freqs)

    out = _flash_varlen_attention(
        q,
        k,
        v,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        softmax_scale=self.softmax_scale,
    )
    out = out.reshape(total, self.num_heads * self.head_dim)
    return self.out_proj(out)


def apply_minimax_h3_varlen_attention():
    """Replace H3's per-segment Python loop with FlashAttention 2 varlen."""
    _h3_dit.MiniMaxH3Attention.forward = _minimax_h3_attention_forward
