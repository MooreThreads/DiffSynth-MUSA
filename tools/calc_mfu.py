"""
MFU (Model FLOPs Utilization) Calculator

Calculate MFU for Wan video model training.

MFU = (Actual TFLOPs/s) / (Peak Device TFLOPs/s) × 100%

Usage:
    # Calculate MFU from training time
    python calc_mfu.py --model 1.3B --batch 1 --frames 81 --height 480 --width 832 \\
                       --num-gpus 8 --time-per-step 10.5 --precision bf16

    # Calculate required time for target MFU
    python calc_mfu.py --model 14B --batch 1 --frames 81 --height 720 --width 1280 \\
                       --num-gpus 8 --target-mfu 50 --precision bf16
"""

import argparse
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calc_flops import MODEL_CONFIGS, calc_flops
from device_info import get_all_devices


from calc_flops import MODEL_CONFIGS, calc_flops
from device_info import get_all_devices


def calculate_mfu(training_tflops, num_gpus, time_per_step_seconds, peak_tflops_per_gpu):
    """
    Calculate MFU from training metrics.

    Args:
        training_tflops: Total training TFLOPs (1e12 FLOPs) for one step
        num_gpus: Number of GPUs
        time_per_step_seconds: Time per training step in seconds
        peak_tflops_per_gpu: Peak TFLOPs/s per GPU

    Returns:
        dict: MFU calculation results
    """
    # Total cluster peak TFLOPs/s
    total_peak_tflops = num_gpus * peak_tflops_per_gpu

    # Actual TFLOPs/s achieved
    actual_tflops_per_second = training_tflops / time_per_step_seconds

    # MFU calculation
    mfu = (actual_tflops_per_second / total_peak_tflops) * 100

    return {
        "training_tflops": training_tflops,
        "actual_tflops_per_second": actual_tflops_per_second,
        "peak_tflops_per_gpu": peak_tflops_per_gpu,
        "total_peak_tflops": total_peak_tflops,
        "time_per_step": time_per_step_seconds,
        "mfu_percent": mfu,
    }


def calculate_time_for_target_mfu(training_tflops, num_gpus, peak_tflops_per_gpu, target_mfu):
    """
    Calculate required time per step to achieve target MFU.

    Args:
        training_tflops: Total training TFLOPs for one step
        num_gpus: Number of GPUs
        peak_tflops_per_gpu: Peak TFLOPs/s per GPU
        target_mfu: Target MFU percentage

    Returns:
        float: Required time per step in seconds
    """
    total_peak_tflops = num_gpus * peak_tflops_per_gpu
    target_tflops_per_second = total_peak_tflops * (target_mfu / 100)
    required_time = training_tflops / target_tflops_per_second
    return required_time


def get_device_peak(precision="bf16"):
    """Auto-detect device and get peak TFLOPs/s."""
    devices = get_all_devices()
    if not devices:
        raise RuntimeError("No GPU devices found")

    # Get first device's peak
    info, peak = devices[0]
    # Map precision to peak dict key
    key_map = {
        "fp16": "fp16_tflops",
        "bf16": "bf16_tflops",
        "fp32": "fp32_tflops",
        "fp8": "fp8_tflops",
    }
    return peak[key_map[precision]], info["device_name"], len(devices)


def main():
    parser = argparse.ArgumentParser(description="MFU Calculator for Wan Training")
    parser.add_argument("--model", type=str, default="1.3B", choices=["1.3B", "5B", "14B", "A14B"])
    parser.add_argument("--batch", "-B", type=int, default=1)
    parser.add_argument("--frames", "-T", type=int, default=81)
    parser.add_argument("--height", "-H", type=int, default=480)
    parser.add_argument("--width", "-W", type=int, default=832)
    parser.add_argument("--num-gpus", type=int, default=None, help="Number of GPUs (auto-detect if not specified)")
    parser.add_argument("--time-per-step", type=float, default=None, help="Observed time per training step (seconds)")
    parser.add_argument("--target-mfu", type=float, default=None, help="Target MFU percentage")
    parser.add_argument("--precision", type=str, default="bf16", choices=["fp16", "bf16", "fp32", "fp8"])
    parser.add_argument("--peak-per-gpu", type=float, default=None, help="Peak TFLOPs/s per GPU (auto-detect if not specified)")
    parser.add_argument("--gradient-accumulation", type=int, default=1, help="Gradient accumulation steps")

    args = parser.parse_args()

    # Auto-detect device info
    if args.peak_per_gpu is None or args.num_gpus is None:
        try:
            peak, device_name, detected_gpus = get_device_peak(args.precision)
            if args.peak_per_gpu is None:
                args.peak_per_gpu = peak
            if args.num_gpus is None:
                args.num_gpus = detected_gpus
            print(f"Auto-detected: {detected_gpus}x {device_name}")
        except RuntimeError as e:
            print(f"Error: {e}")
            print("Please specify --peak-per-gpu and --num-gpus manually.")
            return

    # Calculate FLOPs
    flops_result = calc_flops(args.batch, args.frames, args.height, args.width, args.model)
    # Use TFLOPs (already divided by 1e12)
    training_tflops = flops_result["training_tflops"] * args.gradient_accumulation

    print("\n" + "=" * 70)
    print("MFU Calculation for Wan Training")
    print("=" * 70)

    print(f"\n[Model Configuration]")
    print(f"  Model:              {args.model}")
    print(f"  Hidden dim:         {flops_result['config']['dim']:,}")
    print(f"  FFN dim:            {flops_result['config']['ffn_dim']:,}")
    print(f"  Num layers:         {flops_result['config']['num_layers']}")

    print(f"\n[Input Shape]")
    print(f"  Batch size:         {args.batch}")
    print(f"  Frames (T):         {args.frames}")
    print(f"  Height (H):         {args.height}")
    print(f"  Width (W):          {args.width}")
    print(f"  Sequence length:    {flops_result['config']['sequence_length']:,}")
    print(f"  Gradient accum:     {args.gradient_accumulation}")

    print(f"\n[Hardware]")
    print(f"  Num GPUs:           {args.num_gpus}")
    print(f"  Precision:          {args.precision}")
    print(f"  Peak per GPU:       {args.peak_per_gpu:.1f} TFLOPs/s")
    print(f"  Total peak:         {args.num_gpus * args.peak_per_gpu:.1f} TFLOPs/s")

    print(f"\n[FLOPs]")
    print(f"  Forward FLOPs:      {flops_result['forward_tflops']:.2f} TFLOPs")
    print(f"  Training FLOPs:     {training_tflops:.2f} TFLOPs (3x forward)")

    # Calculate MFU from observed time
    if args.time_per_step is not None:
        result = calculate_mfu(
            training_tflops,
            args.num_gpus,
            args.time_per_step,
            args.peak_per_gpu,
        )

        print(f"\n[MFU Calculation]")
        print(f"  Time per step:      {args.time_per_step:.2f} seconds")
        print(f"  Actual throughput:  {result['actual_tflops_per_second']:.2f} TFLOPs/s")
        print(f"  Peak throughput:    {result['total_peak_tflops']:.1f} TFLOPs/s")
        print(f"  MFU:                {result['mfu_percent']:.2f}%")
        print("=" * 70)

    # Calculate required time for target MFU
    if args.target_mfu is not None:
        required_time = calculate_time_for_target_mfu(
            training_tflops,
            args.num_gpus,
            args.peak_per_gpu,
            args.target_mfu
        )

        target_tflops = args.num_gpus * args.peak_per_gpu * (args.target_mfu / 100)

        print(f"\n[Target MFU: {args.target_mfu}%]")
        print(f"  Required throughput: {target_tflops:.1f} TFLOPs/s")
        print(f"  Required time/step:  {required_time:.2f} seconds")
        print("=" * 70)

    # Show MFU reference table
    if args.time_per_step is None and args.target_mfu is None:
        print(f"\n[MFU Reference Table]")
        print(f"  {'MFU %':>8} {'Time/step':>12} {'Throughput':>15}")
        print(f"  {'-'*35}")
        for mfu in [20, 30, 40, 50, 60, 70, 80]:
            time = calculate_time_for_target_mfu(
                training_tflops, args.num_gpus, args.peak_per_gpu, mfu
            )
            throughput = args.num_gpus * args.peak_per_gpu * (mfu / 100)
            print(f"  {mfu:>7}% {time:>11.2f}s {throughput:>14.1f} TFLOPs/s")
        print("=" * 70)


if __name__ == "__main__":
    main()
