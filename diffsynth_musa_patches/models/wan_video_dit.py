import diffsynth.models.wan_video_dit
import diffsynth.models.wan_video_mot
import torch
import torch.nn.functional as F
from einops import rearrange
from typing import Optional, Tuple
from diffsynth.models.wan_video_dit import modulate
from diffsynth_musa_patches.ops.fused_adaln import fused_layernorm_adaln, fused_gate_residual
from diffsynth_musa_patches.ops.fused_linear_act import fused_bias_gelu


def patchify_for_forward(self, x: torch.Tensor, control_camera_latents_input: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
    """Version of patchify that returns both the rearranged tensor and grid dimensions.

    This is used by WanModel.forward() for FSDP training.
    Returns: (rearranged_x, (f, h, w))
    """
    x = self.patch_embedding(x)
    if self.control_adapter is not None and control_camera_latents_input is not None:
        y_camera = self.control_adapter(control_camera_latents_input)
        x = [u + v for u, v in zip(x, y_camera)]
        x = x[0].unsqueeze(0)

    # Extract grid dimensions before rearranging
    f, h, w = x.shape[2:]

    # Rearrange to sequence format
    x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()

    return x, (f, h, w)


def forward_patched(self,
            x: torch.Tensor,
            timestep: torch.Tensor,
            context: torch.Tensor,
            clip_feature: Optional[torch.Tensor] = None,
            y: Optional[torch.Tensor] = None,
            use_gradient_checkpointing: bool = False,
            use_gradient_checkpointing_offload: bool = False,
            **kwargs,
            ):
    """Patched forward method for WanModel that works with FSDP.

    This fixes the bug where original forward() calls patchify() expecting (x, (f, h, w))
    but patchify() only returns x. We use patchify_for_forward instead.
    """
    from diffsynth.models.wan_video_dit import sinusoidal_embedding_1d
    from diffsynth.core.gradient import gradient_checkpoint_forward

    t = self.time_embedding(
        sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
    t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
    context = self.text_embedding(context)

    if self.has_image_input:
        x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
        clip_embdding = self.img_emb(clip_feature)
        context = torch.cat([clip_embdding, context], dim=1)

    # Use patchify_for_forward which returns (x, (f, h, w))
    x, (f, h, w) = self.patchify_for_forward(x)

    freqs = torch.cat([
        self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

    for block in self.blocks:
        if self.training:
            x = gradient_checkpoint_forward(
                block,
                use_gradient_checkpointing,
                use_gradient_checkpointing_offload,
                x, context, t_mod, freqs
            )
        else:
            x = block(x, context, t_mod, freqs)

    x = self.head(x, t)
    x = self.unpatchify(x, (f, h, w))
    return x


def precompute_freqs_cis_patched(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                   [: (dim // 2)].float() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis

def sinusoidal_embedding_1d_patched(dim, position):
    sinusoid = torch.outer(position.type(torch.float32), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float32, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)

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
        # print("split_end - split_start", split_end, split_start, freqs.shape[-1])
        assert x.dim() == 4 and freqs.dim() == 2
        assert (split_end - split_start) == freqs.shape[-1]
        ctx.save_for_backward(freqs)
        # x.shape ([8, 512, 40, 128]) freqs.shape: ([512, 128])

        y = torch.ops.aten._fused_rope_forward(
            x[..., split_start:split_end].transpose(0,1), freqs, rotary_interleaved, batch_first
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
def fused_rope_apply(qk, freqs_all, num_heads):
    """单独的 RoPE 函数，可以被编译"""
    return RoPEQInplaceBatchNonVarlen.apply(
        rearrange(qk, "b s (n d) -> b s n d", n=num_heads),
        freqs_all, 
        (0, freqs_all.shape[-1], True, False)
    ).flatten(2)

def selfattn_forward_patched(self, x, freqs):
    q = self.norm_q(self.q(x))
    k = self.norm_k(self.k(x))
    v = self.v(x)
    # _fused_rope_forward expects raw theta angles (not cos/sin pairs),
    # internally computes cos(theta), sin(theta) itself.
    # For interleaved mode: repeat each angle -> [θ0,θ0, θ1,θ1, ...]
    angles = freqs.angle().reshape(x.shape[1], -1)  # (S, D//2)
    freqs_all = angles.repeat_interleave(2, dim=-1)  # (S, D)

    q = fused_rope_apply(q, freqs_all, self.num_heads)
    k = fused_rope_apply(k, freqs_all, self.num_heads)
    x = self.attn(q, k, v)
    return self.o(x)
def rope_apply_patched(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_float = x.to(torch.float32)
    # Split into pairs for rotation
     # x.shape ([8, 512, 40, 128]) freqs.shape: ([512, 1, 64])
    x_pairs = x_float.reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2)  # (b, s, n, d//2, 2)
    x_a = x_pairs[..., 0]  # first element of each pair
    x_b = x_pairs[..., 1]  # second element of each pair

    # freqs is complex: cos(theta) + i*sin(theta)
    # Extract cos and sin components
    freqs_cos = freqs.real  # (d//2,) or broadcastable shape
    freqs_sin = freqs.imag

    out_a = x_a * freqs_cos - x_b * freqs_sin
    out_b = x_a * freqs_sin + x_b * freqs_cos

    x_out = torch.stack([out_a, out_b], dim=-1).flatten(2)
    return x_out.to(x.dtype)

def compute_freqs_mot_patched(self, f, h, w, end: int = 1024, theta: float = 10000.0):

    f_freqs_cis = precompute_freqs_cis_patched(self.head_dim - 2 * (self.head_dim // 3), -f, end, theta)
    h_freqs_cis = precompute_freqs_cis_patched(self.head_dim // 3, 0, end, theta)
    w_freqs_cis = precompute_freqs_cis_patched(self.head_dim // 3, 0, end, theta)

    freqs = torch.cat([
        f_freqs_cis[:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        h_freqs_cis[:h].view(1, h, 1, -1).expand(f, h, w, -1),
        w_freqs_cis[:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ], dim=-1).reshape(f * h * w, 1, -1)
    return freqs

@torch.compile(mode="default", fullgraph=False, dynamic=False)
def ditblock_forward_patched(self, x, context, t_mod, freqs):
    has_seq = len(t_mod.shape) == 4
    chunk_dim = 2 if has_seq else 1
    # msa: multi-head self-attention  mlp: multi-layer perceptron
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
        self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=chunk_dim)
    if has_seq:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
            shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
        )
    input_x = modulate(self.norm1(x), shift_msa, scale_msa)
    x = self.gate(x, gate_msa, self.self_attn(input_x, freqs))
    x = x + self.cross_attn(self.norm3(x), context)
    input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
    x = self.gate(x, gate_mlp, self.ffn(input_x))
    return x

def rmsnorm_forward_patched(self, x):
    if hasattr(self, 'normalized_shape'):
        return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)
    else:
        return self.forward(x)


def apply_wan_video_dit():
    diffsynth.models.wan_video_dit.precompute_freqs_cis = precompute_freqs_cis_patched
    diffsynth.models.wan_video_dit.sinusoidal_embedding_1d = sinusoidal_embedding_1d_patched
    # diffsynth.models.wan_video_dit.rope_apply = rope_apply_patched
    diffsynth.models.wan_video_dit.SelfAttention.forward = selfattn_forward_patched
    diffsynth.models.wan_video_dit.DiTBlock.forward = ditblock_forward_patched
    diffsynth.models.wan_video_mot.MotWanModel.compute_freqs_mot = compute_freqs_mot_patched
    diffsynth.models.wan_video_dit.RMSNorm.forward = rmsnorm_forward_patched

apply_wan_video_dit()
