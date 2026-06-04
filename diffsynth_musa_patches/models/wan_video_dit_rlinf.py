"""
RLinf WanModel — monkey-patch approach.

Instead of redefining the entire WanModel class (539 lines in version1),
this module patches only the __init__ of the original WanModel to add
RLinf-specific modules (action_mlp1, action_mlp2, TI2V flags).

The MUSA performance patches (fused_rope, etc.) are applied via
apply_wan_video_dit() from the shared patch module.
"""

import torch.nn as nn
from typing import Tuple, Optional
from diffsynth.models.wan_video_dit import (
    DiTBlock,
    Head,
    MLP,
    precompute_freqs_cis_3d
)
import diffsynth
from diffsynth.models.wan_video_camera_controller import SimpleAdapter
from .wan_video_dit import apply_wan_video_dit

# Apply MUSA performance patches (fused_rope, patched DiTBlock.forward, etc.)
apply_wan_video_dit()


def wan_dit_init_patched(
    self,
    dim: int,
    in_dim: int,
    ffn_dim: int,
    out_dim: int,
    text_dim: int,
    freq_dim: int,
    eps: float,
    patch_size: Tuple[int, int, int],
    num_heads: int,
    num_layers: int,
    has_image_input: bool,
    has_image_pos_emb: bool = False,
    has_ref_conv: bool = False,
    add_control_adapter: bool = False,
    in_dim_control_adapter: int = 24,
    seperated_timestep: bool = False,
    require_vae_embedding: bool = True,
    require_clip_embedding: bool = True,
    fuse_vae_embedding_in_latents: bool = False,
    TI2V2: bool = False,
    TI2V1: bool = False,
    TI2V3: bool = False,
    I2V: bool = False,
    five_frame_condition: bool = True,
    one_frame_condition: bool = False,
):
    # Must use explicit super() — standalone functions don't have __class__ cell
    super(diffsynth.models.wan_video_dit.WanModel, self).__init__()
    self.dim = dim
    self.in_dim = in_dim
    self.freq_dim = freq_dim
    self.has_image_input = has_image_input
    self.patch_size = patch_size
    self.seperated_timestep = seperated_timestep
    self.require_vae_embedding = require_vae_embedding
    self.require_clip_embedding = require_clip_embedding
    self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents

    # RLinf TI2V modes — use the passed-in parameters, not hardcoded values
    self.TI2V1 = TI2V1
    self.TI2V2 = TI2V2
    self.TI2V3 = TI2V3
    self.TI2V4 = False  # action和图像拼接 (not used)
    self.I2V = I2V
    self.five_frame_condition = five_frame_condition
    self.one_frame_condition = one_frame_condition

    print(f"The MODE is TI2V4:{self.TI2V4}")
    print(f"The MODE is TI2V3:{self.TI2V3}")
    print(f"The MODE is TI2V2:{self.TI2V2}")
    print(f"The MODE is TI2V1:{self.TI2V1}")
    print(f'THE MODE is five_frame_condition:{self.five_frame_condition}')
    print(f'THE MODE is one_frame_condition:{self.one_frame_condition}')

    # Action MLPs — added by RLinf, not present in base WanModel
    if I2V or TI2V2 or TI2V1:
        self.action_mlp1 = nn.Sequential(
            nn.Linear(7, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )

    if TI2V2 or TI2V3:
        self.action_mlp2 = nn.Sequential(
            nn.Linear(28, 4 * dim),
            nn.SiLU(),
            nn.Linear(4 * dim, dim)
        )

    # Standard WanModel modules
    self.patch_embedding = nn.Conv3d(
        in_dim, dim, kernel_size=patch_size, stride=patch_size)

    self.time_embedding = nn.Sequential(
        nn.Linear(freq_dim, dim),
        nn.SiLU(),
        nn.Linear(dim, dim)
    )
    self.time_projection = nn.Sequential(
        nn.SiLU(), nn.Linear(dim, dim * 6))
    self.blocks = nn.ModuleList([
        DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps)
        for _ in range(num_layers)
    ])
    self.head = Head(dim, out_dim, patch_size, eps)
    head_dim = dim // num_heads
    self.freqs = precompute_freqs_cis_3d(head_dim)

    if has_image_input:
        self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)
    if has_ref_conv:
        self.ref_conv = nn.Conv2d(16, dim, kernel_size=(2, 2), stride=(2, 2))
    self.has_image_pos_emb = has_image_pos_emb
    self.has_ref_conv = has_ref_conv
    if add_control_adapter:
        self.control_adapter = SimpleAdapter(in_dim_control_adapter, dim, kernel_size=patch_size[1:], stride=patch_size[1:])
    else:
        self.control_adapter = None


# Monkey-patch the original WanModel.__init__ with the RLinf version
diffsynth.models.wan_video_dit.WanModel.__init__ = wan_dit_init_patched

# Re-export WanModel so that model_loader_rlinf.py can import it:
#   model_class = "diffsynth_musa_patches.models.wan_video_dit_rlinf.WanModel"
# This WanModel now has the patched __init__ with action_mlp1/action_mlp2.
from diffsynth.models.wan_video_dit import WanModel
