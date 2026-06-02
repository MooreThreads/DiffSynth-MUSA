"""
Fused bias + GELU(tanh) epilogue for FFN Linear layers.

The standard path:
    F.linear(x, weight, bias)    → cuBLAS matmul+bias, write (M, N) to global memory
    GELU(output)                 → read (M, N) back, apply activation, write (M, N)

Fused path:
    F.linear(x, weight)          → cuBLAS matmul, write (M, N) to global memory
    fused_bias_gelu(raw, bias)   → read (M, N) once, add bias + GELU, write (M, N)

Saves 1 read of (M, N) intermediate. For Wan-14B with ffn_dim=13824 and M=4096:
    saved = 4096 * 13824 * 2 bytes (bf16) = ~108 MB less memory traffic per FFN layer.

Usage:
    from diffsynth_musa_patches.ops.fused_linear_act import fused_bias_gelu

    # Replace:
    #   hidden = nn.Linear(x)   # includes bias
    #   act = GELU(hidden)
    # With:
    #   hidden = F.linear(x, weight)       # matmul only, no bias
    #   act = fused_bias_gelu(hidden, bias)
"""

import torch
import triton
import triton.language as tl


def _next_power_of_2(n):
    return 1 << (n - 1).bit_length()


# ---- GELU(tanh) helpers ----

@triton.jit
def _gelu_tanh_fwd(x):
    kAlpha = 0.7978845608028654  # sqrt(2/pi)
    inner = kAlpha * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + tl.math.tanh(inner))


@triton.jit
def _gelu_tanh_bwd(x):
    kAlpha = 0.7978845608028654
    inner = kAlpha * (x + 0.044715 * x * x * x)
    t = tl.math.tanh(inner)
    sech2 = 1.0 - t * t
    ds_dx = kAlpha * (1.0 + 0.134145 * x * x)
    return 0.5 * (1.0 + t) + 0.5 * x * sech2 * ds_dx


# ---- Forward kernel ----

@triton.jit
def _fused_bias_gelu_fwd_kernel(
    INPUT_ptr, BIAS_ptr, OUT_ptr, SAVED_ptr,
    stride_im, stride_in,
    stride_bn,
    stride_om, stride_on,
    stride_sm, stride_sn,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(INPUT_ptr + row * stride_im + cols * stride_in,
                mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(BIAS_ptr + cols * stride_bn,
                   mask=mask, other=0.0).to(tl.float32)

    pre_act = x + bias

    tl.store(SAVED_ptr + row * stride_sm + cols * stride_sn, pre_act, mask=mask)

    out = _gelu_tanh_fwd(pre_act)
    tl.store(OUT_ptr + row * stride_om + cols * stride_on, out, mask=mask)


# ---- Backward kernel ----

@triton.jit
def _fused_bias_gelu_bwd_kernel(
    D_OUT_ptr, SAVED_ptr,
    # D_INPUT_ptr, D_BIAS_ptr,
    D_INPUT_ptr,
    stride_dom, stride_don,
    stride_sm, stride_sn,
    stride_dim, stride_din,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    d_out = tl.load(D_OUT_ptr + row * stride_dom + cols * stride_don,
                    mask=mask, other=0.0).to(tl.float32)
    saved = tl.load(SAVED_ptr + row * stride_sm + cols * stride_sn,
                    mask=mask, other=0.0).to(tl.float32)

    d_pre_act = d_out * _gelu_tanh_bwd(saved)

    tl.store(D_INPUT_ptr + row * stride_dim + cols * stride_din, d_pre_act, mask=mask)
    # tl.atomic_add(D_BIAS_ptr + cols, d_pre_act, mask=mask)


# ---- Autograd wrapper ----

class FusedBiasGELUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, bias):
        # input: (..., N) — raw GEMM output (no bias), any dim >= 1
        # bias:  (N,)
        orig_shape = input.shape
        x_2d = input.reshape(-1, input.shape[-1])
        M, N = x_2d.shape
        BLOCK_SIZE = _next_power_of_2(N)

        out = torch.empty_like(x_2d)
        saved = torch.empty_like(x_2d)

        _fused_bias_gelu_fwd_kernel[(M,)](
            x_2d, bias, out, saved,
            x_2d.stride(0), x_2d.stride(1),
            bias.stride(0),
            out.stride(0), out.stride(1),
            saved.stride(0), saved.stride(1),
            N=N,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        ctx.save_for_backward(saved, bias)
        ctx.orig_shape = orig_shape
        return out.reshape(orig_shape)

    @staticmethod
    def backward(ctx, d_out):
        saved, bias = ctx.saved_tensors
        d_out_2d = d_out.reshape(-1, d_out.shape[-1])
        M, N = d_out_2d.shape
        BLOCK_SIZE = _next_power_of_2(N)

        d_input = torch.empty_like(d_out_2d)
        # d_bias = torch.zeros(N, dtype=d_out.dtype, device=d_out.device)

        _fused_bias_gelu_bwd_kernel[(M,)](
            d_out_2d, saved,
            # d_input, d_bias,
            d_input,
            d_out_2d.stride(0), d_out_2d.stride(1),
            saved.stride(0), saved.stride(1),
            d_input.stride(0), d_input.stride(1),
            N=N,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # return d_input.reshape(ctx.orig_shape), d_bias
        return d_input.reshape(ctx.orig_shape), d_input.sum(dim=0)

def fused_bias_gelu(input, bias):
    """
    Fused bias addition + GELU(tanh) activation.

    Computes:  out = GELU(input + bias)

    Args:
        input: (M, N) raw GEMM output (from F.linear with bias=None)
        bias:  (N,)   bias parameter

    Returns:
        (M, N) activated output
    """
    return FusedBiasGELUFunction.apply(input, bias)
