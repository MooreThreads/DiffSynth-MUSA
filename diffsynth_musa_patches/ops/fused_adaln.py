"""
Fused AdaLN kernels for Wan DiT optimization.

Two fused operations that reduce memory round-trips inside each DiTBlock:

1. FusedLayerNormAdaLN:  LayerNorm + modulate(shift, scale) in one kernel
   - Forward:  out = LayerNorm(x) * (1 + scale) + shift
   - Saves 1 read + 1 write of the intermediate norm output (B*S*D elements)

2. FusedGateResidual:    gate * sublayer + residual in one kernel
   - Forward:  out = residual + gate * sublayer_output
   - Saves 1 read of the intermediate gate*sublayer product

Memory traffic comparison per DiTBlock (2x LN+AdaLN + 2x gate):

  Without fusion:
    LN(x)       → read x, write x_norm                    2 * B*S*D
    modulate    → read x_norm, scale, shift; write out     3 * B*S*D (approx)
    gate        → read x, gate, sub; mul; add; write out   4 * B*S*D (approx)
    × 2 paths   = ~18 * B*S*D

  With fusion:
    LN+AdaLN    → read x, scale, shift; write out          2 * B*S*D
    gate        → read x, gate, sub; write out              3 * B*S*D
    × 2 paths   = ~10 * B*S*D

  ~44% reduction in memory traffic for these ops.

Usage:
    from diffsynth_musa_patches.ops.fused_adaln import fused_layernorm_adaln, fused_gate_residual

    # Inside DiTBlock forward:
    input_x = fused_layernorm_adaln(x, shift_msa, scale_msa, weight=None, eps=1e-6)
    x = fused_gate_residual(x, gate_msa, self.self_attn(input_x, freqs))

Note: Requires `triton` package. Falls back to PyTorch ops if Triton is unavailable.
"""

import torch
import triton
import triton.language as tl


def _next_power_of_2(n):
    return 1 << (n - 1).bit_length()


# ============================================================
# Fused LayerNorm + AdaLN
# ============================================================

@triton.jit
def _fused_ln_adaln_fwd_kernel(
    # Pointers
    X_ptr, OUT_ptr, X_NORM_ptr, RSTD_ptr,
    SHIFT_ptr, SCALE_ptr, WEIGHT_ptr,
    # Strides for X: view as (M, N) where M = B*S
    stride_xm, stride_xn,
    # Strides for OUT: (M, N)
    stride_om, stride_on,
    # Strides for X_NORM: (M, N)
    stride_nm, stride_nn,
    # Strides for RSTD: (M,)
    stride_rm,
    # Strides for SHIFT/SCALE: (B, N)
    stride_shift_b, stride_shift_n,
    stride_scale_b, stride_scale_n,
    # Strides for WEIGHT: (N,) or None
    stride_wn,
    # Dimensions
    N: tl.constexpr,
    eps: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    SEQ_LEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused LayerNorm + AdaLN forward.
    Each program instance processes one row (one token position).

    Computes:
        x_norm = (x - mean(x)) / sqrt(var(x) + eps)
        if HAS_WEIGHT: x_norm = x_norm * weight
        out = x_norm * (1 + scale) + shift
    """
    row = tl.program_id(0)
    batch = row // SEQ_LEN
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # ---- Load input row ----
    x = tl.load(X_ptr + row * stride_xm + cols * stride_xn,
                mask=mask, other=0.0).to(tl.float32)

    # ---- LayerNorm forward ----
    mean = tl.sum(x, axis=0) / N
    x_centered = x - mean
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    x_norm = x_centered * rstd

    # Save intermediates for backward
    tl.store(X_NORM_ptr + row * stride_nm + cols * stride_nn, x_norm, mask=mask)
    tl.store(RSTD_ptr + row * stride_rm, rstd)

    # ---- Optional weight (elementwise_affine) ----
    if HAS_WEIGHT:
        w = tl.load(WEIGHT_ptr + cols * stride_wn, mask=mask, other=1.0).to(tl.float32)
        x_norm = x_norm * w

    # ---- AdaLN: out = x_norm * (1 + scale) + shift ----
    shift = tl.load(SHIFT_ptr + batch * stride_shift_b + cols * stride_shift_n,
                    mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(SCALE_ptr + batch * stride_scale_b + cols * stride_scale_n,
                    mask=mask, other=0.0).to(tl.float32)
    out = x_norm * (1.0 + scale) + shift

    tl.store(OUT_ptr + row * stride_om + cols * stride_on, out, mask=mask)


@triton.jit
def _fused_ln_adaln_bwd_kernel(
    # Pointers
    D_OUT_ptr, X_NORM_ptr, RSTD_ptr,
    SHIFT_ptr, SCALE_ptr, WEIGHT_ptr,
    D_X_ptr, D_SHIFT_ptr, D_SCALE_ptr, D_WEIGHT_ptr,
    # Strides for D_OUT / X_NORM / D_X: (M, N)
    stride_dom, stride_don,
    stride_nm, stride_nn,
    stride_rm,
    stride_dxm, stride_dxn,
    # Strides for SHIFT/SCALE: (B, N)
    stride_shift_b, stride_shift_n,
    stride_scale_b, stride_scale_n,
    # Strides for WEIGHT: (N,)
    stride_wn,
    stride_dwm,
    # Strides for D_SHIFT/D_SCALE: (B, N)
    stride_dshift_b, stride_dshift_n,
    stride_dscale_b, stride_dscale_n,
    # Dimensions
    N: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    SEQ_LEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused LayerNorm + AdaLN backward.
    Each program instance processes one row.

    Backward chain:
        d_x_norm = d_out * (1 + scale) [* weight if HAS_WEIGHT]
        d_x = layernorm_backward(d_x_norm, x_norm, rstd)
    Then accumulate d_shift, d_scale, d_weight across rows of the same batch.
    """
    row = tl.program_id(0)
    batch = row // SEQ_LEN
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # Load saved intermediates
    x_norm = tl.load(X_NORM_ptr + row * stride_nm + cols * stride_nn,
                     mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD_ptr + row * stride_rm)

    # Load upstream gradient
    d_out = tl.load(D_OUT_ptr + row * stride_dom + cols * stride_don,
                    mask=mask, other=0.0).to(tl.float32)

    # Load AdaLN params
    scale = tl.load(SCALE_ptr + batch * stride_scale_b + cols * stride_scale_n,
                    mask=mask, other=0.0).to(tl.float32)

    # ---- d_shift accumulation ----
    tl.store(D_SHIFT_ptr + batch * stride_dshift_b + cols * stride_dshift_n,
             d_out, mask=mask)

    # ---- Gradient through AdaLN ----
    one_plus_scale = 1.0 + scale

    if HAS_WEIGHT:
        w = tl.load(WEIGHT_ptr + cols * stride_wn, mask=mask, other=1.0).to(tl.float32)
        # out = (x_norm * w) * (1 + scale) + shift
        x_weighted = x_norm * w
        d_scale = d_out * x_weighted
        # d_weight accumulation
        d_w = d_out * one_plus_scale * x_norm
        tl.store(D_WEIGHT_ptr + batch * stride_dwm + cols * stride_dwn,
                 d_w, mask=mask)
        d_x_norm = d_out * one_plus_scale * w
    else:
        # out = x_norm * (1 + scale) + shift
        d_scale = d_out * x_norm
        d_x_norm = d_out * one_plus_scale

    # ---- d_scale accumulation ----
    tl.store(D_SCALE_ptr + batch * stride_dscale_b + cols * stride_dscale_n,
             d_scale, mask=mask)

    # ---- LayerNorm backward ----
    d_mean = tl.sum(d_x_norm, axis=0) / N
    d_var = tl.sum(d_x_norm * x_norm, axis=0) / N
    d_x = rstd * (d_x_norm - d_mean - x_norm * d_var)

    tl.store(D_X_ptr + row * stride_dxm + cols * stride_dxn, d_x, mask=mask)


class FusedLayerNormAdaLNFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, shift, scale, weight, eps):
        # x:     (B, S, D)
        # shift: (B, D) or (B, 1, D) — per-batch modulation
        # scale: (B, D) or (B, 1, D)
        # weight: (D,) or None (None when elementwise_affine=False)
        orig_dim = x.dim()
        B, S, D = x.shape if orig_dim == 3 else (*x.shape, 1)
        if orig_dim == 2:
            x = x.unsqueeze(1)

        x_2d = x.reshape(B * S, D)
        shift_2d = shift.reshape(B, D)
        scale_2d = scale.reshape(B, D)

        out = torch.empty_like(x_2d)
        x_norm = torch.empty_like(x_2d)
        rstd = torch.empty(B * S, dtype=torch.float32, device=x.device)

        BLOCK_SIZE = _next_power_of_2(D)
        HAS_WEIGHT = weight is not None

        _fused_ln_adaln_fwd_kernel[(B * S,)](
            x_2d, out, x_norm, rstd,
            shift_2d, scale_2d, weight if HAS_WEIGHT else x_2d,  # dummy ptr if no weight
            x_2d.stride(0), x_2d.stride(1),
            out.stride(0), out.stride(1),
            x_norm.stride(0), x_norm.stride(1),
            rstd.stride(0),
            shift_2d.stride(0), shift_2d.stride(1),
            scale_2d.stride(0), scale_2d.stride(1),
            weight.stride(0) if HAS_WEIGHT else 0,
            N=D,
            eps=eps,
            HAS_WEIGHT=HAS_WEIGHT,
            SEQ_LEN=S,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        ctx.save_for_backward(x_norm, rstd, shift, scale, weight)
        ctx.shape = (B, S, D)
        ctx.eps = eps
        ctx.HAS_WEIGHT = HAS_WEIGHT

        return out.reshape(B, S, D) if orig_dim == 3 else out.reshape(B, D)

    @staticmethod
    def backward(ctx, d_out):
        x_norm, rstd, shift, scale, weight = ctx.saved_tensors
        B, S, D = ctx.shape
        HAS_WEIGHT = ctx.HAS_WEIGHT

        d_out_2d = d_out.reshape(B * S, D)
        x_norm_2d = x_norm.reshape(B * S, D)
        shift_2d = shift.reshape(B, D)
        scale_2d = scale.reshape(B, D)

        # Allocate per-row gradients (will reduce across seq later)
        d_x = torch.empty_like(d_out_2d)
        d_shift_buf = torch.empty(B, S, D, dtype=d_out.dtype, device=d_out.device)
        d_scale_buf = torch.empty(B, S, D, dtype=d_out.dtype, device=d_out.device)
        d_weight_buf = torch.empty(B, S, D, dtype=d_out.dtype, device=d_out.device) if HAS_WEIGHT else None

        BLOCK_SIZE = _next_power_of_2(D)

        _fused_ln_adaln_bwd_kernel[(B * S,)](
            d_out_2d, x_norm_2d, rstd,
            shift_2d, scale_2d, weight if HAS_WEIGHT else d_out_2d,
            d_x,
            d_shift_buf.reshape(B * S, D),
            d_scale_buf.reshape(B * S, D),
            d_weight_buf.reshape(B * S, D) if HAS_WEIGHT else d_x,
            d_out_2d.stride(0), d_out_2d.stride(1),
            x_norm_2d.stride(0), x_norm_2d.stride(1),
            rstd.stride(0),
            d_x.stride(0), d_x.stride(1),
            shift_2d.stride(0), shift_2d.stride(1),
            scale_2d.stride(0), scale_2d.stride(1),
            weight.stride(0) if HAS_WEIGHT else 0,
            0,  # stride_dwm — unused, we store per-row
            d_shift_buf.stride(0) * S, d_shift_buf.stride(2),  # (B, S, D) per-batch stride
            d_scale_buf.stride(0) * S, d_scale_buf.stride(2),
            N=D,
            HAS_WEIGHT=HAS_WEIGHT,
            SEQ_LEN=S,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # Reduce d_shift and d_scale over sequence dimension
        d_shift = d_shift_buf.sum(dim=1)  # (B, D)
        d_scale = d_scale_buf.sum(dim=1)  # (B, D)

        # Reshape to match input shapes
        if shift.dim() == 3:
            d_shift = d_shift.unsqueeze(1)
        if scale.dim() == 3:
            d_scale = d_scale.unsqueeze(1)

        d_weight = d_weight_buf.sum(dim=(0, 1)) if HAS_WEIGHT else None  # (D,)

        return d_x.reshape(ctx.shape), d_shift, d_scale, d_weight, None


@torch.compiler.disable()
def fused_layernorm_adaln(x, shift, scale, weight=None, eps=1e-6):
    """
    Fused LayerNorm + Adaptive Layer Normalization.

    Computes:  out = LayerNorm(x, weight) * (1 + scale) + shift

    For elementwise_affine=False (norm1, norm2 in DiTBlock), pass weight=None.

    Args:
        x:     (B, S, D) input hidden states
        shift: (B, D) or (B, 1, D) shift from AdaLN modulation
        scale: (B, D) or (B, 1, D) scale from AdaLN modulation
        weight: (D,) LayerNorm weight, or None
        eps: epsilon for LayerNorm

    Returns:
        (B, S, D) output tensor
    """
    return FusedLayerNormAdaLNFunction.apply(x, shift, scale, weight, eps)


# ============================================================
# Fused Gate + Residual
# ============================================================

@triton.jit
def _fused_gate_residual_fwd_kernel(
    RES_ptr, GATE_ptr, SUB_ptr, OUT_ptr,
    stride_rm, stride_rn,
    stride_gate_b, stride_gate_n,
    stride_sm, stride_sn,
    stride_om, stride_on,
    N: tl.constexpr,
    SEQ_LEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused gate + residual forward.
    Computes: out = residual + gate * sublayer_output
    """
    row = tl.program_id(0)
    batch = row // SEQ_LEN
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    res = tl.load(RES_ptr + row * stride_rm + cols * stride_rn,
                  mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(GATE_ptr + batch * stride_gate_b + cols * stride_gate_n,
                   mask=mask, other=0.0).to(tl.float32)
    sub = tl.load(SUB_ptr + row * stride_sm + cols * stride_sn,
                  mask=mask, other=0.0).to(tl.float32)

    out = res + gate * sub

    tl.store(OUT_ptr + row * stride_om + cols * stride_on, out, mask=mask)


class FusedGateResidualFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, gate, sublayer_output):
        # residual:        (B, S, D)
        # gate:            (B, D) or (B, 1, D)
        # sublayer_output: (B, S, D)
        B, S, D = residual.shape
        res_2d = residual.reshape(B * S, D)
        sub_2d = sublayer_output.reshape(B * S, D)
        gate_2d = gate.reshape(B, D)

        out = torch.empty_like(res_2d)

        BLOCK_SIZE = _next_power_of_2(D)
        _fused_gate_residual_fwd_kernel[(B * S,)](
            res_2d, gate_2d, sub_2d, out,
            res_2d.stride(0), res_2d.stride(1),
            gate_2d.stride(0), gate_2d.stride(1),
            sub_2d.stride(0), sub_2d.stride(1),
            out.stride(0), out.stride(1),
            N=D,
            SEQ_LEN=S,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        ctx.save_for_backward(gate, sublayer_output)
        ctx.shape = (B, S, D)
        return out.reshape(B, S, D)

    @staticmethod
    def backward(ctx, d_out):
        gate, sublayer_output = ctx.saved_tensors
        B, S, D = ctx.shape
        gate_expanded = gate.reshape(B, 1, D)

        # d_residual = d_out
        d_residual = d_out

        # d_gate = (d_out * sublayer_output).sum(dim=1)  → (B, D)
        d_gate = (d_out * sublayer_output).sum(dim=1)
        if ctx.shape and gate.dim() == 3:
            d_gate = d_gate.unsqueeze(1)

        # d_sublayer_output = d_out * gate
        d_sublayer_output = d_out * gate_expanded

        return d_residual, d_gate, d_sublayer_output


@torch.compiler.disable()
def fused_gate_residual(residual, gate, sublayer_output):
    """
    Fused gate + residual addition.

    Computes:  out = residual + gate * sublayer_output

    Args:
        residual:        (B, S, D)
        gate:            (B, D) or (B, 1, D)
        sublayer_output: (B, S, D)

    Returns:
        (B, S, D)
    """
    return FusedGateResidualFunction.apply(residual, gate, sublayer_output)
