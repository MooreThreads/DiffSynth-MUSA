"""MiniMax H3 attention optimizations kept outside the installed DiffSynth tree."""

from __future__ import annotations

import torch
from flash_attn import flash_attn_varlen_func
from diffsynth.models import minimax_h3_dit as _h3_dit
from diffsynth_musa_patches.ops.fused_h3_swiglu import fused_swiglu


_H3_HEAD_DIM = 128
_H3_ROTARY_DIM = 96


class _MiniMaxH3FusedRoPE(torch.autograd.Function):
    """MUSA fused RoPE for H3's non-interleaved (half/half) layout."""

    @staticmethod
    def forward(ctx, x_rot, rope_freqs):
        # H3 packs all samples into one token dimension, whereas the MUSA op
        # consumes SBHD. Insert a singleton batch dimension without changing
        # the H3 [tokens, heads, rotary_dim] layout.
        ctx.save_for_backward(rope_freqs)
        return torch.ops.aten._fused_rope_forward(
            x_rot.unsqueeze(1),
            rope_freqs,
            False,  # H3 rotates the first and second halves, not even/odd pairs.
            False,  # Input is sequence-first (SBHD).
        ).squeeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        (rope_freqs,) = ctx.saved_tensors
        grad_input = torch.ops.aten._fused_rope_backward(
            grad_output.unsqueeze(1),
            rope_freqs,
            False,
            False,
        ).squeeze(1)
        return grad_input, None


def _apply_minimax_h3_rope(x: torch.Tensor, rope_freqs: torch.Tensor) -> torch.Tensor:
    """Apply H3 RoPE, using MUSA fusion only for the rotary prefix.

    H3 uses a 128-wide attention head with a 96-wide rotary prefix. The final
    32 channels must pass through unchanged. ``rope_freqs`` contains raw theta
    angles for all 96 rotary channels, matching DiffSynth's reference path.
    """
    if x.ndim != 3:
        raise ValueError(f"H3 RoPE expects [tokens, heads, dim], got {list(x.shape)}")
    if rope_freqs.ndim != 2:
        raise ValueError(
            f"H3 rope_freqs expects [tokens, rotary_dim], got {list(rope_freqs.shape)}"
        )
    if rope_freqs.shape[0] != x.shape[0]:
        raise ValueError(
            "H3 RoPE token count mismatch: "
            f"x has {x.shape[0]}, rope_freqs has {rope_freqs.shape[0]}"
        )

    rotary_dim = rope_freqs.shape[-1]
    if x.shape[-1] != _H3_HEAD_DIM or rotary_dim != _H3_ROTARY_DIM:
        raise ValueError(
            "H3 fused RoPE requires head_dim=128 and rotary_dim=96, got "
            f"head_dim={x.shape[-1]} and rotary_dim={rotary_dim}"
        )

    # Retain the upstream implementation on CPU/CUDA. This patch is an H3-only
    # MUSA optimization and does not alter Wan or other model families.
    if x.device.type != "musa":
        return _h3_dit._apply_rope(x, rope_freqs)
    if rope_freqs.device != x.device:
        raise ValueError(
            f"H3 rope_freqs must be on {x.device}, got {rope_freqs.device}"
        )

    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    # muDNN's fused kernel requires FP32 angle/frequency metadata. The H3
    # pipeline may materialize this buffer as BF16 under autocast; upcast only
    # the small metadata tensor while keeping Q/K and the output in BF16.
    fused_freqs = rope_freqs.float()
    fused_rot = _MiniMaxH3FusedRoPE.apply(x_rot, fused_freqs)
    return torch.cat((fused_rot, x_pass), dim=-1)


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
        q = _apply_minimax_h3_rope(q, rope_freqs)
        k = _apply_minimax_h3_rope(k, rope_freqs)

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


def _minimax_h3_mlp_forward(self, x):
    return self.fc2(fused_swiglu(self.fc1(x)))


def apply_minimax_h3_fused_swiglu():
    """Use fused SwiGLU in H3 main and token-refiner MLPs."""
    _h3_dit.MiniMaxH3MLP.forward = _minimax_h3_mlp_forward
