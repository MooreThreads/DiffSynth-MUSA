import contextlib
import gc
import logging
import math
import os
import subprocess
from dataclasses import dataclass
from datetime import timedelta
from typing import Generator, Iterable, List, Optional, Set, Union

from .model_flops import wan_dit_flops as _wan_dit_flops

logger = logging.getLogger(__name__)

# hardcoded BF16 type peak flops for Moore Threads S4000, and S5000 GPU
def get_peak_flops(device_name: str) -> int:
    try:
        # Run the lspci command and capture the output
        result = subprocess.run(["lspci", "-d", "1ed5:"], stdout=subprocess.PIPE, text=True)
        # Filter the output for lines containing both "NVIDIA" and "H100"
        filtered_lines = [
            line
            for line in result.stdout.splitlines()
            if "NVIDIA" in line and "H100" in line
        ]
        # Join all filtered lines into a single string
        device_name = " ".join(filtered_lines) or device_name
    except FileNotFoundError as e:
        logger.warning(f"Error running lspci: {e}, fallback to use device_name")
    if "A100" in device_name:
        # data from https://www.nvidia.com/en-us/data-center/a100/
        return 312e12
    elif "H100" in device_name:
        # data from https://www.nvidia.com/en-us/data-center/h100/
        # NOTE: Specifications are one-half lower without sparsity.
        if "NVL" in device_name:
            return 835e12
        elif "PCIe" in device_name:
            return 756e12
        else:  # for H100 SXM and other variants
            return 989e12
    elif "H200" in device_name:
        # data from https://www.nvidia.com/en-us/data-center/h200/
        return 989e12
    else:  # for other GPU types, assume A100
        logger.warning(f"Peak flops undefined for: {device_name}, fallback to A100")
        return 312e12


@dataclass(frozen=True)
class Color:
    black = "\033[30m"
    red = "\033[31m"
    green = "\033[32m"
    yellow = "\033[33m"
    blue = "\033[34m"
    magenta = "\033[35m"
    cyan = "\033[36m"
    white = "\033[37m"
    reset = "\033[39m"


@dataclass(frozen=True)
class NoColor:
    black = ""
    red = ""
    green = ""
    yellow = ""
    blue = ""
    magenta = ""
    cyan = ""
    white = ""
    reset = ""

def wan_dit_flops(B, L, S=512, h=5120, ffn_dim=13824, num_layers=40, factor=3):
    """Compatibility wrapper for the legacy short-argument API."""

    return _wan_dit_flops(
        B,
        L,
        S,
        hidden_size=h,
        ffn_dim=ffn_dim,
        num_layers=num_layers,
        factor=factor,
    )


# ---------------------------------------------------------------------------
# Text Encoder FLOPs (WanTextEncoder / UMT5-based)
# ---------------------------------------------------------------------------
# Architecture: self-attention only, gated FFN (gate + fc1 + fc2)
# Defaults: dim=4096, dim_attn=4096, dim_ffn=10240, num_layers=24
def wan_text_encoder_flops(B, L, h=4096, dim_attn=4096, ffn_dim=10240, num_layers=24, factor=1):
    """FLOPs for Wan text encoder forward pass.

    Per layer:
      - QKV + O projections:  8 * B * L * h * dim_attn
      - Self-attn QK^T + @V:  4 * B * L^2 * dim_attn
      - Gated FFN (gate+fc1+fc2): 6 * B * L * h * ffn_dim
    """
    flops_per_layer = (
        8 * B * L * h * dim_attn        # QKV+O projections
        + 4 * B * L * L * dim_attn       # QK^T + Attn@V
        + 6 * B * L * h * ffn_dim        # gated FFN
    )
    return factor * num_layers * flops_per_layer


# ---------------------------------------------------------------------------
# VAE Encoder FLOPs
# ---------------------------------------------------------------------------
def _conv3d_flops(B, cin, cout, kt, kh, kw, t, h, w):
    return 2 * B * cin * cout * kt * kh * kw * t * h * w

def _conv2d_flops(bt, cin, cout, kh, kw, h, w):
    return 2 * bt * cin * cout * kh * kw * h * w

def _residual_block_flops(B, in_dim, out_dim, t, h, w):
    f = _conv3d_flops(B, in_dim, out_dim, 3, 3, 3, t, h, w)
    f += _conv3d_flops(B, out_dim, out_dim, 3, 3, 3, t, h, w)
    if in_dim != out_dim:
        f += _conv3d_flops(B, in_dim, out_dim, 1, 1, 1, t, h, w)
    return f

def _attention_block_flops(B, dim, t, h, w):
    n = h * w
    bt = B * t
    f = _conv2d_flops(bt, dim, dim * 3, 1, 1, h, w)   # to_qkv
    f += 2 * bt * n * n * dim                            # QK^T
    f += 2 * bt * n * n * dim                            # Attn@V
    f += _conv2d_flops(bt, dim, dim, 1, 1, h, w)        # proj
    return f

def _compute_vae_encoder_flops(B, T, H, W, in_ch, dim, z_dim,
                               dim_mult, num_res_blocks,
                               temporal_downsample, factor):
    dims = [dim * u for u in [1] + list(dim_mult)]
    z2 = z_dim * 2
    f = 0

    # Initial conv
    f += _conv3d_flops(B, in_ch, dims[0], 3, 3, 3, T, H, W)

    ct, ch, cw = T, H, W

    # Encoder stages
    for i in range(len(dim_mult)):
        in_d, out_d = dims[i], dims[i + 1]
        for j in range(num_res_blocks):
            f += _residual_block_flops(B, in_d if j == 0 else out_d, out_d, ct, ch, cw)
        # Downsample (except last stage)
        if i < len(dim_mult) - 1:
            nh, nw = ch // 2, cw // 2
            # Spatial Conv2d(dim, dim, 3, stride=2)
            f += _conv2d_flops(B * ct, out_d, out_d, 3, 3, nh, nw)
            if temporal_downsample[i]:
                # Temporal CausalConv3d(dim, dim, (3,1,1), stride=(2,1,1))
                nt = ct // 2
                f += _conv3d_flops(B, out_d, out_d, 3, 1, 1, nt, nh, nw)
                ct = nt
            ch, cw = nh, nw

    # Middle
    out_d = dims[-1]
    f += _residual_block_flops(B, out_d, out_d, ct, ch, cw)
    f += _attention_block_flops(B, out_d, ct, ch, cw)
    f += _residual_block_flops(B, out_d, out_d, ct, ch, cw)

    # Head conv
    f += _conv3d_flops(B, out_d, z2, 3, 3, 3, ct, ch, cw)
    # 1x1 conv (mu / log_var)
    f += _conv3d_flops(B, z2, z2, 1, 1, 1, ct, ch, cw)

    return factor * f


def wan_vae_encoder_flops(B, T, H, W, version="2.1", factor=1):
    """Estimate FLOPs for Wan VAE encoder (forward only).

    Args:
        B: Batch size
        T: Number of video frames
        H, W: Spatial dimensions in pixels
        version: "2.1" (WanVideoVAE, dim=96, z=16) or "2.2" (WanVideoVAE38, dim=160, z=48)
        factor: 1 for forward only
    """
    if version == "2.1":
        return _compute_vae_encoder_flops(
            B, T, H, W, in_ch=3, dim=96, z_dim=16,
            dim_mult=(1, 2, 4, 4), num_res_blocks=2,
            temporal_downsample=(False, True, True), factor=factor)
    elif version == "2.2":
        # patchify: 3ch -> 12ch, H/2, W/2
        return _compute_vae_encoder_flops(
            B, T, H // 2, W // 2, in_ch=12, dim=160, z_dim=48,
            dim_mult=(1, 2, 4, 4), num_res_blocks=2,
            temporal_downsample=(False, True, True), factor=factor)
    else:
        raise ValueError(f"Unknown VAE version: {version}")


if __name__ == "__main__":
    B, T, H, W = 1, 81, 480, 832
    L_dit = ((T - 1 )// 4 + 1) * (H // 16) * (W // 16)
    S = 512

    print("=== Wan 2.1 (A14B) Training FLOPs per step ===")
    dit   = wan_dit_flops(B, L_dit, S, h=5120, ffn_dim=13824, num_layers=40, factor=3)
    vae   = wan_vae_encoder_flops(B, T, H, W, version="2.1", factor=1)
    tenc  = wan_text_encoder_flops(B, S, h=4096, dim_attn=4096, ffn_dim=10240, num_layers=24, factor=1)
    print(f"  DiT fwd+bwd:       {dit} FLOPs")
    print(f"  VAE encoder fwd:   {vae} FLOPs")
    print(f"  Text encoder fwd:  {tenc} FLOPs")
    print(f"  Total:             {dit + vae + tenc} FLOPs")
    print(f"  VAE/DiT ratio:     {vae/dit*100:.1f}%")
    print(f"  TEnc/DiT ratio:    {tenc/dit*100:.1f}%")
