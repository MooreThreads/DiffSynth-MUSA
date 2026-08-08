"""Fused SwiGLU forward/backward for MiniMax H3 MLPs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_fwd_kernel(x, out, n_elements, hidden_size: tl.constexpr,
                       BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    row = offsets // hidden_size
    col = offsets - row * hidden_size
    gate_offsets = row * (2 * hidden_size) + col
    up_offsets = gate_offsets + hidden_size
    gate = tl.load(x + gate_offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(x + up_offsets, mask=mask, other=0.0).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    tl.store(out + offsets, gate * sigmoid * up, mask=mask)


@triton.jit
def _swiglu_bwd_kernel(grad_out, x, grad_x, n_elements,
                       hidden_size: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    row = offsets // hidden_size
    col = offsets - row * hidden_size
    gate_offsets = row * (2 * hidden_size) + col
    up_offsets = gate_offsets + hidden_size
    grad = tl.load(grad_out + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(x + gate_offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(x + up_offsets, mask=mask, other=0.0).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    silu = gate * sigmoid
    grad_gate = grad * up * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    grad_up = grad * silu
    tl.store(grad_x + gate_offsets, grad_gate, mask=mask)
    tl.store(grad_x + up_offsets, grad_up, mask=mask)


class _FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if x.shape[-1] % 2:
            raise ValueError(f"SwiGLU input width must be even, got {x.shape[-1]}")
        x = x.contiguous()
        hidden_size = x.shape[-1] // 2
        out = torch.empty((*x.shape[:-1], hidden_size), device=x.device, dtype=x.dtype)
        n_elements = out.numel()
        _swiglu_fwd_kernel[(triton.cdiv(n_elements, 256),)](
            x, out, n_elements, hidden_size=hidden_size, BLOCK_SIZE=256,
        )
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        grad_x = torch.empty_like(x)
        hidden_size = x.shape[-1] // 2
        n_elements = grad_out.numel()
        _swiglu_bwd_kernel[(triton.cdiv(n_elements, 256),)](
            grad_out, x, grad_x, n_elements,
            hidden_size=hidden_size, BLOCK_SIZE=256,
        )
        return grad_x


def fused_swiglu(x):
    """Compute ``silu(x[..., :D]) * x[..., D:]`` with fused gradients."""
    if x.device.type != "musa":
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up
    return _FusedSwiGLU.apply(x)
