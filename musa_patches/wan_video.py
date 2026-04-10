import diffsynth.models.wan_video_dit
import diffsynth.models.wan_video_mot
import torch
from einops import rearrange
from typing import Optional, Tuple
from diffsynth.models.wan_video_dit import modulate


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


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                   [: (dim // 2)].float() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis

def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float32), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float32, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)

@torch.compiler.disable()
def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_float = x.to(torch.float32)
    # Split into pairs for rotation
    x_pairs = x_float.reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2)  # (b, s, n, d//2, 2)
    x_a = x_pairs[..., 0]  # first element of each pair
    x_b = x_pairs[..., 1]  # second element of each pair

    # freqs is complex: cos(theta) + i*sin(theta)
    # Extract cos and sin components
    freqs_cos = freqs.real  # (d//2,) or broadcastable shape
    freqs_sin = freqs.imag

    # Apply rotation: (a + bi) * (cos + i*sin) = (a*cos - b*sin) + i*(a*sin + b*cos)
    out_a = x_a * freqs_cos - x_b * freqs_sin
    out_b = x_a * freqs_sin + x_b * freqs_cos

    # Reassemble and flatten
    x_out = torch.stack([out_a, out_b], dim=-1).flatten(2)
    return x_out.to(x.dtype)

def compute_freqs_mot(self, f, h, w, end: int = 1024, theta: float = 10000.0):
    def precompute_freqs_cis(dim: int, start: int = 0, end: int = 1024, theta: float = 10000.0):
        # 1d rope precompute
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                    [: (dim // 2)].float() / dim))
        freqs = torch.outer(torch.arange(start, end, device=freqs.device), freqs)
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
        return freqs_cis

    f_freqs_cis = precompute_freqs_cis(self.head_dim - 2 * (self.head_dim // 3), -f, end, theta)
    h_freqs_cis = precompute_freqs_cis(self.head_dim // 3, 0, end, theta)
    w_freqs_cis = precompute_freqs_cis(self.head_dim // 3, 0, end, theta)

    freqs = torch.cat([
        f_freqs_cis[:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        h_freqs_cis[:h].view(1, h, 1, -1).expand(f, h, w, -1),
        w_freqs_cis[:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ], dim=-1).reshape(f * h * w, 1, -1)
    return freqs

@torch.compile
def ditblock_forward(self, x, context, t_mod, freqs):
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


diffsynth.models.wan_video_dit.precompute_freqs_cis = precompute_freqs_cis
diffsynth.models.wan_video_dit.sinusoidal_embedding_1d = sinusoidal_embedding_1d
diffsynth.models.wan_video_dit.rope_apply = rope_apply
diffsynth.models.wan_video_dit.DiTBlock.forward = ditblock_forward
diffsynth.models.wan_video_mot.MotWanModel.compute_freqs_mot = compute_freqs_mot


# Also patch the reference in wan_video pipeline module (important for FSDP training)
# The pipeline imports sinusoidal_embedding_1d at module level, so we need to patch that reference too
import diffsynth.pipelines.wan_video as wan_video_pipeline
wan_video_pipeline.sinusoidal_embedding_1d = sinusoidal_embedding_1d
print("[MUSA Patch] Patched sinusoidal_embedding_1d in wan_video pipeline module")

# # Add patchify_for_forward method to WanModel for FSDP compatibility
# diffsynth.models.wan_video_dit.WanModel.patchify_for_forward = patchify_for_forward

# # Patch WanModel.forward to use patchify_for_forward (fixes bug in original forward)
# diffsynth.models.wan_video_dit.WanModel.forward = forward_patched


def convert_scalar_params_to_1d(model):
    """Convert all scalar (0D) parameters to 1D tensors for FSDP2 compatibility.

    FSDP2 doesn't support scalar parameters. This function should be called
    AFTER model weights are loaded but BEFORE accelerator.prepare().

    These parameters (log_scale, logit_bias) are NOT used in any forward/backward
    computation in Wan model, so changing their shape from [] to [1] has zero
    impact on training results.
    """
    import torch.nn as nn

    converted = []
    for name, module in model.named_modules():
        for param_name, param in list(module.named_parameters(recurse=False)):
            if param.dim() == 0:  # Scalar parameter (0D tensor)
                # Create a new 1D parameter with the same value
                new_param = nn.Parameter(param.data.reshape(1))
                setattr(module, param_name, new_param)
                full_name = f"{name}.{param_name}" if name else param_name
                converted.append(full_name)

    if converted:
        print(f"[FSDP2 Patch] Converted scalar params to 1D: {converted}")

    return model
