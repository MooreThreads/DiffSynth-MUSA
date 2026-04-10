"""
Wan Video DiT FLOPs Calculator

Calculate FLOPs for Wan video models (1.3B, 5B, 14B, A14B).

Usage:
    python calc_flops.py --model 1.3B --batch 1 --frames 81 --height 480 --width 832
    python calc_flops.py --model A14B --batch 1 --frames 49 --height 480 --width 832
"""

import argparse


# Model configurations
# VAE compression factors:
# - Wan 2.1 series (1.3B, 14B): spatial 8x, temporal 4x, total 32x
# - Wan 2.2 TI2V-5B: spatial 16x, temporal 4x, total 64x
# - Wan 2.2 I2V-A14B: spatial 8x, temporal 4x, total 32x (uses Wan2.1 VAE)
MODEL_CONFIGS = {
    "1.3B": {
        "dim": 1536,
        "ffn_dim": 8960,
        "num_heads": 12,
        "num_layers": 30,
        "in_dim": 16,
        "out_dim": 16,
        "text_dim": 4096,
        "patch_size": (1, 2, 2),
        "vae_spatial_compression": 8,   # Wan 2.1 VAE
        "vae_temporal_compression": 4,
    },
    "5B": {
        "dim": 3072,
        "ffn_dim": 14336,
        "num_heads": 24,
        "num_layers": 30,
        "in_dim": 48,
        "out_dim": 48,
        "text_dim": 4096,
        "patch_size": (1, 2, 2),
        "vae_spatial_compression": 16,  # Wan 2.2 VAE
        "vae_temporal_compression": 4,
    },
    "14B": {
        "dim": 5120,
        "ffn_dim": 13824,
        "num_heads": 40,
        "num_layers": 40,
        "in_dim": 16,
        "out_dim": 16,
        "text_dim": 4096,
        "patch_size": (1, 2, 2),
        "vae_spatial_compression": 8,   # Wan 2.1 VAE
        "vae_temporal_compression": 4,
    },
    "A14B": {
        "dim": 5120,
        "ffn_dim": 13824,
        "num_heads": 40,
        "num_layers": 42,              # Wan 2.2 I2V-A14B has 42 layers
        "in_dim": 16,
        "out_dim": 16,
        "text_dim": 4096,
        "patch_size": (1, 2, 2),
        "vae_spatial_compression": 8,   # Uses Wan 2.1 VAE
        "vae_temporal_compression": 4,
    },
}

# Text token length (typically 256 for T5 encoder)
TEXT_TOKEN_LENGTH = 256


def calc_flops(B, T, H, W, model_name="1.3B"):
    """
    Calculate FLOPs for Wan DiT model.

    Args:
        B: Batch size
        T: Number of frames
        H: Height
        W: Width
        model_name: Model size ("1.3B", "5B", "14B")

    Returns:
        dict: FLOPs breakdown
    """
    config = MODEL_CONFIGS[model_name]
    d = config["dim"]
    d_ffn = config["ffn_dim"]
    N = config["num_layers"]
    in_dim = config["in_dim"]
    out_dim = config["out_dim"]
    patch_size = config["patch_size"]
    L = TEXT_TOKEN_LENGTH

    # VAE compression factors
    # - Wan 2.1: spatial 8x, temporal 4x (WanVideoVAE)
    # - Wan 2.2 TI2V-5B: spatial 16x, temporal 4x (WanVideoVAE38)
    vae_spatial = config["vae_spatial_compression"]
    vae_temporal = config["vae_temporal_compression"]

    # Sequence length after VAE compression and patching
    # VAE compresses: T/vae_temporal, H/vae_spatial, W/vae_spatial
    # Wan VAE temporal compression: first frame separate, then every 4 frames -> 1
    # So compressed T = 1 + (T-1)//vae_temporal
    # Then patch_size divides by 2 in spatial dimensions
    pf, ph, pw = patch_size
    compressed_t = 1 + (T - 1) // vae_temporal
    n = (compressed_t // pf) * (H // vae_spatial // ph) * (W // vae_spatial // pw)

    # ====== FLOPs per DiT Block ======
    # Self-Attention: Q, K, V, O projections + attention computation
    # Q, K, V, O: 4 * 2 * n * d^2 = 8nd^2
    # Attention: 4 * n^2 * d (QK^T, softmax, AV)
    self_attn_flops = 8 * n * d * d + 4 * n * n * d

    # Cross-Attention: Q, K, V, O projections + attention with text
    # Q, K, V, O: 8nd^2
    # Attention: 4 * n * L * d
    cross_attn_flops = 8 * n * d * d + 4 * n * L * d

    # FFN: 2 layers (dim -> ffn_dim -> dim)
    # Each layer: 2 * n * d * d_ffn
    ffn_flops = 4 * n * d * d_ffn

    # Per block
    block_flops = self_attn_flops + cross_attn_flops + ffn_flops

    # ====== Total DiT Blocks ======
    dit_flops = N * block_flops

    # ====== Embedding layers ======
    # Patch embedding (Conv3d): 2 * in_dim * d * prod(patch_size) * n
    patch_flops = 2 * in_dim * d * (pf * ph * pw) * n

    # Text embedding: 2 layers, each 2 * L * text_dim * d
    text_emb_flops = 4 * L * config["text_dim"] * d

    # Time embedding: 2 * freq_dim * d + 2 * d * d (time projection)
    # freq_dim = 256
    time_emb_flops = 2 * 256 * d + 2 * d * d + 2 * d * 6 * d  # time_embedding + time_projection

    # ====== Output Head ======
    # LayerNorm + Linear: 2 * n * d * out_dim * prod(patch_size)
    head_flops = 2 * n * d * out_dim * (pf * ph * pw)

    # ====== Total Forward FLOPs ======
    forward_flops = dit_flops + patch_flops + text_emb_flops + time_emb_flops + head_flops
    forward_flops *= B

    # Training FLOPs (forward + backward ≈ 3x forward)
    training_flops = 3 * forward_flops

    return {
        "model": model_name,
        "config": {
            "B": B, "T": T, "H": H, "W": W,
            "dim": d, "ffn_dim": d_ffn, "num_layers": N,
            "sequence_length": n,
        },
        "breakdown": {
            "self_attn_per_block": self_attn_flops,
            "cross_attn_per_block": cross_attn_flops,
            "ffn_per_block": ffn_flops,
            "block_total": block_flops,
            "dit_blocks": dit_flops,
            "patch_embedding": patch_flops,
            "text_embedding": text_emb_flops,
            "time_embedding": time_emb_flops,
            "head": head_flops,
        },
        "forward_flops": forward_flops,
        "training_flops": training_flops,
        "forward_tflops": forward_flops / 1e12,
        "training_tflops": training_flops / 1e12,
    }


def format_number(n):
    """Format large numbers with units."""
    if n >= 1e15:
        return f"{n/1e15:.2f} P"
    elif n >= 1e12:
        return f"{n/1e12:.2f} T"
    elif n >= 1e9:
        return f"{n/1e9:.2f} G"
    elif n >= 1e6:
        return f"{n/1e6:.2f} M"
    else:
        return f"{n:.0f}"


def main():
    parser = argparse.ArgumentParser(description="Wan Video DiT FLOPs Calculator")
    parser.add_argument("--model", type=str, default="1.3B", choices=["1.3B", "5B", "14B", "A14B"],
                        help="Model size")
    parser.add_argument("--batch", "-B", type=int, default=1, help="Batch size")
    parser.add_argument("--frames", "-T", type=int, default=81, help="Number of frames")
    parser.add_argument("--height", "-H", type=int, default=480, help="Height")
    parser.add_argument("--width", "-W", type=int, default=832, help="Width")
    parser.add_argument("--all", action="store_true", help="Compare all model sizes")

    args = parser.parse_args()

    if args.all:
        # Compare all models
        print("=" * 80)
        print(f"Wan Video FLOPs Comparison (B={args.batch}, T={args.frames}, H={args.height}, W={args.width})")
        print("=" * 80)
        print(f"{'Model':<8} {'Seq Len':>10} {'Forward TFLOPs':>15} {'Training TFLOPs':>16}")
        print("-" * 80)

        for model_name in ["1.3B", "5B", "14B"]:
            result = calc_flops(args.batch, args.frames, args.height, args.width, model_name)
            print(f"{model_name:<8} {result['config']['sequence_length']:>10,} "
                  f"{result['forward_tflops']:>15.2f} {result['training_tflops']:>16.2f}")

        print("=" * 80)
    else:
        result = calc_flops(args.batch, args.frames, args.height, args.width, args.model)

        print("\n" + "=" * 60)
        print(f"Wan {args.model} Model FLOPs Calculation")
        print("=" * 60)
        print(f"\nInput Shape:")
        print(f"  Batch size (B):  {args.batch}")
        print(f"  Frames (T):      {args.frames}")
        print(f"  Height (H):      {args.height}")
        print(f"  Width (W):       {args.width}")
        print(f"  Sequence length: {result['config']['sequence_length']:,}")

        print(f"\nModel Config:")
        print(f"  Hidden dim (d):      {result['config']['dim']:,}")
        print(f"  FFN dim:             {result['config']['ffn_dim']:,}")
        print(f"  Num layers:          {result['config']['num_layers']}")

        print(f"\nFLOPs Breakdown (per sample):")
        bd = result['breakdown']
        print(f"  Self-Attn/block:     {format_number(bd['self_attn_per_block'])}")
        print(f"  Cross-Attn/block:    {format_number(bd['cross_attn_per_block'])}")
        print(f"  FFN/block:            {format_number(bd['ffn_per_block'])}")
        print(f"  Total/block:          {format_number(bd['block_total'])}")
        print(f"  All DiT blocks:       {format_number(bd['dit_blocks'])}")
        print(f"  Patch embedding:     {format_number(bd['patch_embedding'])}")
        print(f"  Text embedding:      {format_number(bd['text_embedding'])}")
        print(f"  Time embedding:      {format_number(bd['time_embedding'])}")
        print(f"  Output head:         {format_number(bd['head'])}")

        print(f"\nTotal FLOPs:")
        print(f"  Forward pass:        {format_number(result['forward_flops'])} ({result['forward_tflops']:.2f} TFLOPs)")
        print(f"  Training (3x):       {format_number(result['training_flops'])} ({result['training_tflops']:.2f} TFLOPs)")
        print("=" * 60)


if __name__ == "__main__":
    main()
