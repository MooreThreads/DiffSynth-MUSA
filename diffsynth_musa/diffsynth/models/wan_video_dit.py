import diffsynth.models.wan_video_dit
import torch
from einops import rearrange
from diffsynth_musa import IS_MUSA


class RoPEQInplaceBatchNonVarlen(torch.autograd.Function):
    """
    limiation:
    1. pre_op backward cannot use self output(e.g. softmax).
    2. if you call backward directly and pass in dy, be careful that dy is overwritten.
    """

    @staticmethod
    def forward(ctx, x, freqs, custom_metadata):
        (
            split_start,
            split_end,
            rotary_interleaved,
            batch_first,
        ) = ctx.custom_metadata = custom_metadata
        assert x.dim() == 4 and freqs.dim() == 2
        assert (split_end - split_start) == freqs.shape[-1]
        ctx.save_for_backward(freqs)
        # x.shape ([8, 512, 40, 128]) freqs.shape: ([512, 128])
        x_slice_t = x[..., split_start:split_end].transpose(0, 1)
        y = torch.ops.aten._fused_rope_forward(
            x_slice_t, freqs, rotary_interleaved, batch_first
        )

        # x.data[..., split_start:split_end] = y # Using `tensor.data` does not affect `tensor._version`.
        x[..., split_start:split_end] = y.transpose(0,1)

        return x

    @staticmethod
    def backward(ctx, dy):
        (freqs,) = ctx.saved_tensors
        (
            split_start,
            split_end,
            rotary_interleaved,
            batch_first,
        ) = ctx.custom_metadata
        sub_dy = dy[..., split_start:split_end].transpose(0,1)
        dx = torch.ops.aten._fused_rope_backward(
            sub_dy, freqs, rotary_interleaved, batch_first
        )

        dy[..., split_start:split_end] = dx.transpose(0,1)
        return dy, None, None

@torch.compiler.disable()
def fused_rope_apply(qk, freqs, num_heads):
    """Adapt upstream complex cis frequencies to the MUSA fused RoPE operator."""
    # The fused operator takes interleaved raw theta angles, not complex cis.
    angles = freqs.angle().reshape(qk.shape[1], -1)
    freqs_all = angles.repeat_interleave(2, dim=-1).to(dtype=torch.float32)
    return RoPEQInplaceBatchNonVarlen.apply(
        rearrange(qk, "b s (n d) -> b s n d", n=num_heads),
        freqs_all,
        (0, freqs_all.shape[-1], True, False)
    ).flatten(2)


def apply_wan_video_dit():
    if IS_MUSA:
        # MUSA uses fused RoPE; CUDA keeps the upstream implementation unchanged.
        diffsynth.models.wan_video_dit.rope_apply = fused_rope_apply
        diffsynth.models.wan_video_dit.DiTBlock.forward = torch.compile(
            diffsynth.models.wan_video_dit.DiTBlock.forward,
            mode="default", fullgraph=False, dynamic=False,
        )

apply_wan_video_dit()
