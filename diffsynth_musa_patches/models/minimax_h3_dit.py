"""MiniMax H3 attention optimizations kept outside the installed DiffSynth tree."""

from __future__ import annotations

import os
import torch
from flash_attn import flash_attn_varlen_func
from diffsynth.models import minimax_h3_dit as _h3_dit
from diffsynth_musa_patches.ops.deterministic_index_select import (
    deterministic_index_select,
)
from diffsynth_musa_patches.ops.fused_h3_swiglu import fused_swiglu


_H3_HEAD_DIM = 128
_H3_ROTARY_DIM = 96
_H3_DETERMINISTIC_ADALN_ENABLED = False


def _h3_index_select(source, indices):
    if _H3_DETERMINISTIC_ADALN_ENABLED:
        return deterministic_index_select(source, indices)
    return source.index_select(0, indices)


def _deterministic_modulate_scale_shift(x, shift, scale, indices):
    selected_scale = deterministic_index_select(scale, indices)
    selected_shift = deterministic_index_select(shift, indices)
    return (x * (1.0 + selected_scale) + selected_shift).to(x.dtype)


def _deterministic_modulate_gate(x, gate, other, indices):
    selected_gate = deterministic_index_select(gate, indices)
    return (x + selected_gate * other).to(x.dtype)


def apply_minimax_h3_deterministic_adaln():
    """Remove repeated-index atomic accumulation from H3 AdaLN backward."""
    global _H3_DETERMINISTIC_ADALN_ENABLED
    _H3_DETERMINISTIC_ADALN_ENABLED = True
    _h3_dit._modulate_scale_shift = _deterministic_modulate_scale_shift
    _h3_dit._modulate_gate = _deterministic_modulate_gate
    print(
        "[MiniMax-H3][deterministic-adaln] enabled repeated-index backward",
        flush=True,
    )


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


def _minimax_h3_mlp_forward_compile_candidate(self, x):
    """Tensor-only MLP candidate for a narrowly scoped compile A/B.

    This intentionally excludes attention, packed-sequence metadata and the
    FSDP2/checkpoint boundary.  It deliberately uses the reference tensor
    expression instead of the custom fused SwiGLU op so Inductor can own the
    pointwise fusion when the caller explicitly opts in.
    """
    hidden = self.fc1(x)
    gate, up = hidden.chunk(2, dim=-1)
    return self.fc2(torch.nn.functional.silu(gate) * up)


def _compile_h3_mlp_forward_if_requested():
    enabled = os.environ.get("MINIMAX_H3_COMPILE_MLP", "0").lower() not in {
        "0", "false", "off", "no"
    }
    if not enabled:
        return
    backend = os.environ.get("MINIMAX_H3_COMPILE_BACKEND", "inductor")
    mode = os.environ.get("MINIMAX_H3_COMPILE_MODE", "default")
    fullgraph = os.environ.get("MINIMAX_H3_COMPILE_FULLGRAPH", "0").lower() in {
        "1", "true", "on", "yes"
    }
    compiled = torch.compile(
        _minimax_h3_mlp_forward_compile_candidate,
        backend=backend,
        mode=mode,
        fullgraph=fullgraph,
        dynamic=False,
    )

    def _compiled_mlp_forward(self, x):
        return compiled(self, x)

    _h3_dit.MiniMaxH3MLP.forward = _compiled_mlp_forward
    print(
        "[MiniMax-H3][compile] enabled scope=mlp backend="
        f"{backend} mode={mode} fullgraph={fullgraph} dynamic=False",
        flush=True,
    )


def apply_minimax_h3_fused_swiglu():
    """Use fused SwiGLU in H3 main and token-refiner MLPs."""
    _h3_dit.MiniMaxH3MLP.forward = _minimax_h3_mlp_forward


def apply_minimax_h3_local_compile():
    """Opt-in compile of only the pure-tensor H3 MLP subgraph."""
    _compile_h3_mlp_forward_if_requested()


def _compile_h3_modulation_if_requested():
    enabled = os.environ.get("MINIMAX_H3_COMPILE_MODULATION", "1").lower() not in {
        "0", "false", "off", "no"
    }
    if not enabled:
        return
    backend = os.environ.get("MINIMAX_H3_COMPILE_BACKEND", "inductor")
    mode = os.environ.get("MINIMAX_H3_COMPILE_MODE", "default")
    fullgraph = os.environ.get("MINIMAX_H3_COMPILE_FULLGRAPH", "0").lower() in {
        "1", "true", "on", "yes"
    }
    scale_shift = torch.compile(
        _h3_dit._modulate_scale_shift,
        backend=backend, mode=mode, fullgraph=fullgraph, dynamic=False,
    )
    gate = torch.compile(
        _h3_dit._modulate_gate,
        backend=backend, mode=mode, fullgraph=fullgraph, dynamic=False,
    )
    _h3_dit._modulate_scale_shift = scale_shift
    _h3_dit._modulate_gate = gate
    print(
        "[MiniMax-H3][compile] enabled scope=modulation "
        f"backend={backend} mode={mode} fullgraph={fullgraph} dynamic=False",
        flush=True,
    )


def apply_minimax_h3_modulation_compile():
    """Default-enabled compile of H3's tensor-only modulation helpers."""
    _compile_h3_modulation_if_requested()


def _compile_h3_adaln_proj_if_requested():
    enabled = os.environ.get("MINIMAX_H3_COMPILE_ADALN_PROJ", "1").lower() not in {
        "0", "false", "off", "no"
    }
    if not enabled:
        return
    backend = os.environ.get("MINIMAX_H3_COMPILE_BACKEND", "inductor")
    mode = os.environ.get("MINIMAX_H3_COMPILE_MODE", "default")
    fullgraph = os.environ.get("MINIMAX_H3_COMPILE_FULLGRAPH", "0").lower() in {
        "1", "true", "on", "yes"
    }
    compiled = torch.compile(
        _h3_dit.MiniMaxH3AdalnProj.forward,
        backend=backend, mode=mode, fullgraph=fullgraph, dynamic=False,
    )
    _h3_dit.MiniMaxH3AdalnProj.forward = compiled
    print(
        "[MiniMax-H3][compile] enabled scope=adaln_proj "
        f"backend={backend} mode={mode} fullgraph={fullgraph} dynamic=False",
        flush=True,
    )


def apply_minimax_h3_adaln_proj_compile():
    """Default-enabled compile of the SiLU/Linear AdaLN projection."""
    _compile_h3_adaln_proj_if_requested()


def _h3_norm_modulation_candidate(norm, x, shift, scale, indices):
    h = norm(x)
    return (
        h * (1.0 + _h3_index_select(scale, indices))
        + _h3_index_select(shift, indices)
    ).to(h.dtype)


def _compile_h3_norm_modulation_if_requested():
    enabled = os.environ.get("MINIMAX_H3_COMPILE_NORM_MODULATION", "1").lower() not in {
        "0", "false", "off", "no"
    }
    if not enabled:
        return
    backend = os.environ.get("MINIMAX_H3_COMPILE_BACKEND", "inductor")
    mode = os.environ.get("MINIMAX_H3_COMPILE_MODE", "default")
    fullgraph = os.environ.get("MINIMAX_H3_COMPILE_FULLGRAPH", "0").lower() in {
        "1", "true", "on", "yes"
    }
    norm_modulation = torch.compile(
        _h3_norm_modulation_candidate,
        backend=backend, mode=mode, fullgraph=fullgraph, dynamic=False,
    )

    def _dit_block_forward(
        self, x, *, t_emb, combined_indices, rope_freqs, cu_seqlens, max_seqlen
    ):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaln_proj(t_emb)
        )
        residual = x
        h = norm_modulation(self.norm1, x, shift_msa, scale_msa, combined_indices)
        h = self.attn(
            h,
            rope_freqs=rope_freqs,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        x = _h3_dit._modulate_gate(residual, gate_msa, h, combined_indices)
        residual = x
        h = norm_modulation(self.norm2, x, shift_mlp, scale_mlp, combined_indices)
        h = self.mlp(h)
        return _h3_dit._modulate_gate(residual, gate_mlp, h, combined_indices)

    _h3_dit.MiniMaxH3DiTBlock.forward = _dit_block_forward
    print(
        "[MiniMax-H3][compile] enabled scope=norm_modulation "
        f"backend={backend} mode={mode} fullgraph={fullgraph} dynamic=False",
        flush=True,
    )


def apply_minimax_h3_norm_modulation_compile():
    """Default-enabled compile of RMSNorm plus indexed modulation."""
    _compile_h3_norm_modulation_if_requested()


def _h3_final_layer_candidate(self, x, *, t_emb, inverse_indices):
    # Inline the tiny projection expression so this compiled final-layer graph
    # does not call the separately compiled MiniMaxH3AdalnProj.forward.
    proj = self.adaln_proj
    modulation = torch.nn.functional.silu(t_emb)
    modulation = proj.linear(modulation)
    modulation = modulation.view(
        modulation.shape[0] * proj.modality_num,
        proj.expand_ratio * proj.hidden_size,
    )
    shift, scale = modulation.chunk(proj.expand_ratio, dim=-1)
    h = self.norm(x)
    h = (
        h * (1.0 + _h3_index_select(scale, inverse_indices))
        + _h3_index_select(shift, inverse_indices)
    ).to(h.dtype)
    return self.video_out(h), self.audio_out(h)


def _compile_h3_final_layer_if_requested():
    enabled = os.environ.get("MINIMAX_H3_COMPILE_FINAL_LAYER", "1").lower() not in {
        "0", "false", "off", "no"
    }
    if not enabled:
        return
    backend = os.environ.get("MINIMAX_H3_COMPILE_BACKEND", "inductor")
    mode = os.environ.get("MINIMAX_H3_COMPILE_MODE", "default")
    fullgraph = os.environ.get("MINIMAX_H3_COMPILE_FULLGRAPH", "0").lower() in {
        "1", "true", "on", "yes"
    }
    compiled = torch.compile(
        _h3_final_layer_candidate,
        backend=backend, mode=mode, fullgraph=fullgraph, dynamic=False,
    )
    _h3_dit.MiniMaxH3FinalLayer.forward = compiled
    print(
        "[MiniMax-H3][compile] enabled scope=final_layer "
        f"backend={backend} mode={mode} fullgraph={fullgraph} dynamic=False",
        flush=True,
    )


def apply_minimax_h3_final_layer_compile():
    """Default-enabled compile of the complete tensor-only H3 final layer."""
    _compile_h3_final_layer_if_requested()
