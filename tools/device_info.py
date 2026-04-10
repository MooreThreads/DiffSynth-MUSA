"""
Device Information and Peak FLOPs Calculator

Calculate theoretical peak FLOPs for GPU/MUSA devices by querying device properties.

Supported devices:
- NVIDIA CUDA GPUs
- Moore Threads MUSA GPUs

Usage:
    python device_info.py
    python device_info.py --device cuda:0
    python device_info.py --device musa:0
"""

import argparse
import subprocess
import sys


def get_cuda_device_info(device_id=0):
    """Get NVIDIA CUDA device information."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None

        props = torch.cuda.get_device_properties(device_id)
        device_name = props.name
        total_memory = props.total_memory / (1024**3)  # GB

        # Get compute capability
        major, minor = torch.cuda.get_device_capability(device_id)
        compute_capability = f"{major}.{minor}"

        # Try to get SM count and clock from nvidia-smi
        sm_count = None
        clock_mhz = None

        try:
            result = subprocess.run(
                ["nvidia-smi", "-i", str(device_id), "--query-gpu=sm_count,clock.gr", "-f=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                parts = result.stdout.strip().split(", ")
                if len(parts) >= 2:
                    sm_count = int(parts[0])
                    clock_str = parts[1]
                    # Parse clock (e.g., "1950 MHz")
                    clock_mhz = int(clock_str.split()[0])
        except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
            pass

        # Fallback: estimate SM count from device name
        if sm_count is None:
            sm_count = estimate_sm_count(device_name, major)

        # Get clock from torch if nvidia-smi failed
        if clock_mhz is None:
            # Default boost clock for estimation
            clock_mhz = props.multi_processor_count * 100 // props.multi_processor_count if props.multi_processor_count > 0 else 1500

        return {
            "backend": "CUDA",
            "device_id": device_id,
            "device_name": device_name,
            "compute_capability": compute_capability,
            "total_memory_gb": total_memory,
            "sm_count": sm_count or props.multi_processor_count,
            "clock_mhz": clock_mhz,
            "cuda_cores": estimate_cuda_cores(device_name, sm_count or props.multi_processor_count, major),
        }

    except ImportError:
        return None


def get_musa_device_info(device_id=0):
    """Get Moore Threads MUSA device information."""
    try:
        import torch
        import torch_musa

        if not torch.musa.is_available():
            return None

        props = torch.musa.get_device_properties(device_id)
        device_name = props.name
        total_memory = props.total_memory / (1024**3)  # GB

        # MUSA devices typically have similar architecture to NVIDIA
        # Try to get MP count
        mp_count = getattr(props, 'multi_processor_count', None)

        # Try mthreads-gmi for more info (similar to nvidia-smi)
        sm_count = None
        clock_mhz = None

        try:
            result = subprocess.run(
                ["mthreads-gmi", "-i", str(device_id), "--query-gpu=mp_count,clock.gr", "-f=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                parts = result.stdout.strip().split(", ")
                if len(parts) >= 2:
                    sm_count = int(parts[0])
                    clock_str = parts[1]
                    clock_mhz = int(clock_str.split()[0])
        except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
            pass

        if sm_count is None:
            sm_count = mp_count or estimate_sm_count_musa(device_name)

        if clock_mhz is None:
            clock_mhz = 1800  # Default estimate for MUSA

        return {
            "backend": "MUSA",
            "device_id": device_id,
            "device_name": device_name,
            "compute_capability": "N/A",
            "total_memory_gb": total_memory,
            "sm_count": sm_count,
            "clock_mhz": clock_mhz,
            "cuda_cores": estimate_cuda_cores_musa(device_name, sm_count),
        }

    except ImportError:
        return None


def estimate_sm_count(device_name, compute_major):
    """Estimate SM count from device name (fallback)."""
    # Common NVIDIA GPU SM counts
    sm_map = {
        "A100": 108,
        "A800": 108,
        "H100": 132,
        "H800": 132,
        "H200": 132,
        "RTX 4090": 128,
        "RTX 4080": 76,
        "RTX 4070": 46,
        "RTX 3090": 82,
        "RTX 3080": 68,
        "RTX 3070": 46,
        "V100": 80,
        "T4": 40,
        "L4": 48,
        "L40": 76,
        "L40S": 76,
        "A10": 72,
        "A10G": 72,
        "A30": 80,
        "A40": 84,
    }

    for key, sm in sm_map.items():
        if key in device_name:
            return sm

    # Fallback based on compute capability
    if compute_major >= 9:  # Hopper
        return 132
    elif compute_major >= 8:  # Ampere
        return 108
    elif compute_major >= 7:  # Volta/Turing
        return 80
    else:
        return 40


def estimate_sm_count_musa(device_name):
    """Estimate SM count for MUSA devices."""
    # Moore Threads GPU SM counts (approximate)
    if "S5000" in device_name:
        return 60
    elif "S4000" in device_name or "S3000" in device_name:
        return 60
    elif "S80" in device_name or "S70" in device_name:
        return 48
    elif "MTT" in device_name:
        return 40
    else:
        return 48


def get_musa_peak_flops_from_spec(device_name):
    """
    Get official peak FLOPs for MUSA devices based on published specifications.
    Returns dict with official specs or None if not found.

    Note: These are theoretical peak values. Practical performance is typically
    80-85% of theoretical peak due to memory bandwidth and other factors.
    """
    # Specs based on official documentation and benchmarking
    # S5000: Measured BF16 ~412 TFLOPs, theoretical ~500 TFLOPs (82% efficiency)
    # S4000: BF16=128 TFLOPS theoretical
    spec_map = {
        "S5000": {
            "fp8_tflops": 1000,   # Theoretical
            "bf16_tflops": 500,   # Theoretical (~412 measured practical)
            "fp16_tflops": 500,   # Theoretical (~396 measured practical)
            "fp32_tflops": 250,   # Theoretical (~205 measured practical)
        },
        "S4000": {
            "fp8_tflops": 256,
            "bf16_tflops": 128,
            "fp16_tflops": 128,
            "fp32_tflops": 16,
        },
        "S3000": {
            "fp8_tflops": 256,
            "bf16_tflops": 128,
            "fp16_tflops": 128,
            "fp32_tflops": 16,
        },
    }

    for key, specs in spec_map.items():
        if key in device_name:
            return specs
    return None


def benchmark_peak_flops(device_type="cuda", device_id=0, matrix_size=16384, iterations=5):
    """
    Benchmark actual peak FLOPs by measuring matrix multiplication performance.

    Args:
        device_type: "cuda" or "musa"
        device_id: Device ID to benchmark
        matrix_size: Size of square matrix for benchmarking
        iterations: Number of iterations for timing

    Returns:
        dict with measured TFLOPs for each precision, or None if benchmark fails
    """
    import time
    import numpy as np

    try:
        import torch

        if device_type == "musa":
            import torch_musa
            device = torch.device(f"musa:{device_id}")
            torch.musa.set_device(device_id)
            sync_fn = torch.musa.synchronize
        else:
            device = torch.device(f"cuda:{device_id}")
            torch.cuda.set_device(device_id)
            sync_fn = torch.cuda.synchronize

        results = {}

        dtypes = [
            (torch.bfloat16, "bf16"),
            (torch.float16, "fp16"),
            (torch.float32, "fp32"),
        ]

        for dtype, name in dtypes:
            try:
                a = torch.randn(matrix_size, matrix_size, dtype=dtype, device=device)
                b = torch.randn(matrix_size, matrix_size, dtype=dtype, device=device)

                # Warmup
                c = torch.matmul(a, b)
                sync_fn()

                # Benchmark
                times = []
                for _ in range(iterations):
                    start = time.perf_counter()
                    c = torch.matmul(a, b)
                    sync_fn()
                    end = time.perf_counter()
                    times.append(end - start)

                elapsed = np.median(times)
                flops = 2 * (matrix_size ** 3)
                tflops = flops / elapsed / 1e12
                results[f"{name}_tflops_measured"] = round(tflops, 1)

                del a, b, c
                if device_type == "musa":
                    torch.musa.empty_cache()
                else:
                    torch.cuda.empty_cache()

            except Exception as e:
                results[f"{name}_tflops_measured"] = None

        return results

    except Exception as e:
        return None


def estimate_cuda_cores(device_name, sm_count, compute_major):
    """Estimate CUDA cores."""
    # CUDA cores per SM based on architecture
    cores_per_sm = {
        9: 128,   # Hopper
        8: 128,   # Ampere (128 FP32 per SM, but can vary)
        7: 64,    # Volta/Turing
        6: 64,    # Pascal
    }

    cores = cores_per_sm.get(compute_major, 128)
    return sm_count * cores


def estimate_cuda_cores_musa(device_name, sm_count):
    """Estimate cores for MUSA devices."""
    # MUSA architecture similar to Ampere
    return sm_count * 128


def calculate_peak_flops(info):
    """
    Calculate theoretical peak FLOPs.

    For MUSA devices: Use official specifications when available.
    For CUDA devices: Calculate based on SM count and clock.
    """
    # Check if we have official specs for MUSA devices
    if info.get("backend") == "MUSA":
        official_specs = get_musa_peak_flops_from_spec(info["device_name"])
        if official_specs:
            return official_specs

    sm_count = info["sm_count"]
    clock_ghz = info["clock_mhz"] / 1000

    # Tensor Core FLOPs per SM per clock cycle
    # Based on NVIDIA architecture:
    # - Ampere/Hopper: ~256-512 FP16 FLOPs per SM per clock
    # - Using conservative estimate of 256 for general calculation

    # FP16/BF16 Tensor Core (dense matrix)
    fp16_flops_per_sm_per_clock = 256

    # FP32 (CUDA cores, not Tensor Core)
    fp32_flops_per_sm_per_clock = 128

    # FP8 (double the FP16 rate on Hopper+)
    fp8_flops_per_sm_per_clock = 512

    # Calculate peak FLOPs (in TFLOPs)
    peak_fp16_tflops = sm_count * fp16_flops_per_sm_per_clock * clock_ghz / 1000
    peak_fp32_tflops = sm_count * fp32_flops_per_sm_per_clock * clock_ghz / 1000
    peak_fp8_tflops = sm_count * fp8_flops_per_sm_per_clock * clock_ghz / 1000
    peak_bf16_tflops = peak_fp16_tflops  # Similar to FP16

    return {
        "fp16_tflops": peak_fp16_tflops,
        "bf16_tflops": peak_bf16_tflops,
        "fp32_tflops": peak_fp32_tflops,
        "fp8_tflops": peak_fp8_tflops,
    }


def calculate_mfu(actual_tflops, peak_tflops):
    """Calculate MFU (Model FLOPs Utilization)."""
    if peak_tflops == 0:
        return 0
    return (actual_tflops / peak_tflops) * 100


def print_device_info(info, peak_flops):
    """Print formatted device information."""
    print("\n" + "=" * 70)
    print(f"Device Information: {info['device_name']}")
    print("=" * 70)
    print(f"Backend:            {info['backend']}")
    print(f"Device ID:          {info['device_id']}")
    print(f"Compute Capability: {info['compute_capability']}")
    print(f"Total Memory:       {info['total_memory_gb']:.1f} GB")
    print(f"SM/MP Count:        {info['sm_count']}")
    print(f"Estimated Cores:    {info['cuda_cores']}")
    print(f"Graphics Clock:     {info['clock_mhz']} MHz")

    # Check if using official specs
    is_official = info.get("backend") == "MUSA" and get_musa_peak_flops_from_spec(info['device_name']) is not None

    print("\n" + "-" * 70)
    if is_official:
        print("Peak Performance (Official Specifications):")
    else:
        print("Theoretical Peak Performance (Estimated):")
    print("-" * 70)
    print(f"{'Precision':<12} {'Peak TFLOPs':>15} {'Peak PFLOPs/s':>15}")
    print(f"{'-'*42}")
    print(f"{'FP16':<12} {peak_flops['fp16_tflops']:>15.1f} {peak_flops['fp16_tflops']/1000:>14.2f}")
    print(f"{'BF16':<12} {peak_flops['bf16_tflops']:>15.1f} {peak_flops['bf16_tflops']/1000:>14.2f}")
    print(f"{'FP32':<12} {peak_flops['fp32_tflops']:>15.1f} {peak_flops['fp32_tflops']/1000:>14.2f}")
    print(f"{'FP8':<12} {peak_flops['fp8_tflops']:>15.1f} {peak_flops['fp8_tflops']/1000:>14.2f}")
    print("=" * 70)


def get_all_devices():
    """Get information for all available devices."""
    devices = []

    # Try CUDA devices
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                info = get_cuda_device_info(i)
                if info:
                    peak = calculate_peak_flops(info)
                    devices.append((info, peak))
    except ImportError:
        pass

    # Try MUSA devices
    try:
        import torch
        import torch_musa
        if torch.musa.is_available():
            for i in range(torch.musa.device_count()):
                info = get_musa_device_info(i)
                if info:
                    peak = calculate_peak_flops(info)
                    devices.append((info, peak))
    except ImportError:
        pass

    return devices


def main():
    parser = argparse.ArgumentParser(description="Device Information and Peak FLOPs Calculator")
    parser.add_argument("--device", type=str, default=None, help="Device to query (e.g., cuda:0, musa:0)")
    parser.add_argument("--all", action="store_true", help="Show all available devices")
    parser.add_argument("--benchmark", action="store_true",
                        help="Run actual benchmark to measure peak FLOPs")
    parser.add_argument("--matrix-size", type=int, default=16384,
                        help="Matrix size for benchmarking (default: 16384)")
    parser.add_argument("--calculate-mfu", type=float, default=None,
                        help="Calculate MFU for given actual TFLOPs/s")
    parser.add_argument("--precision", type=str, default="bf16",
                        choices=["fp16", "bf16", "fp32", "fp8"],
                        help="Precision for MFU calculation")

    args = parser.parse_args()

    # Map precision name to dict key
    precision_key_map = {
        "fp16": "fp16_tflops",
        "bf16": "bf16_tflops",
        "fp32": "fp32_tflops",
        "fp8": "fp8_tflops",
    }
    precision_key = precision_key_map[args.precision]

    if args.benchmark:
        # Run benchmark mode
        print("=" * 70)
        print("Running Peak FLOPs Benchmark")
        print("=" * 70)

        # Detect device type
        try:
            import torch
            import torch_musa
            if torch.musa.is_available():
                device_type = "musa"
                device_id = 0
            elif torch.cuda.is_available():
                device_type = "cuda"
                device_id = 0
            else:
                print("No GPU device available for benchmarking.")
                return
        except ImportError:
            print("PyTorch not available for benchmarking.")
            return

        # Get theoretical peak for comparison
        devices = get_all_devices()
        if devices:
            _, peak = devices[0]
            theoretical_bf16 = peak['bf16_tflops']
            print(f"Theoretical BF16 Peak: {theoretical_bf16:.1f} TFLOPs/s\n")

        # Run benchmark
        results = benchmark_peak_flops(device_type, device_id, args.matrix_size)

        if results:
            print(f"Benchmark Results (Matrix Size: {args.matrix_size}x{args.matrix_size}):")
            print("-" * 50)
            print(f"{'Precision':<12} {'Measured TFLOPs/s':<20} {'MFU':<10}")
            print("-" * 50)

            for dtype_name in ["bf16", "fp16", "fp32"]:
                key = f"{dtype_name}_tflops_measured"
                if results.get(key):
                    measured = results[key]
                    peak_key = f"{dtype_name}_tflops"
                    if devices and peak_key in peak:
                        mfu = calculate_mfu(measured, peak[peak_key])
                        print(f"{dtype_name.upper():<12} {measured:<20.1f} {mfu:<10.1f}%")
                    else:
                        print(f"{dtype_name.upper():<12} {measured:<20.1f} {'N/A':<10}")
                else:
                    print(f"{dtype_name.upper():<12} {'Failed':<20} {'N/A':<10}")

            print("=" * 50)

        return

    if args.all:
        devices = get_all_devices()
        if not devices:
            print("No CUDA or MUSA devices found.")
            return

        for info, peak in devices:
            print_device_info(info, peak)

        # Summary table
        print("\n" + "=" * 80)
        print("Summary: All Devices Peak Performance")
        print("=" * 80)
        print(f"{'Device':<20} {'SMs':>6} {'Clock':>8} {'FP16 TFLOPs':>14} {'BF16 TFLOPs':>14}")
        print("-" * 80)
        for info, peak in devices:
            print(f"{info['device_name']:<20} {info['sm_count']:>6} "
                  f"{info['clock_mhz']:>7}MHz {peak['fp16_tflops']:>14.1f} {peak['bf16_tflops']:>14.1f}")
        print("=" * 80)

        # Multi-GPU aggregate
        if len(devices) > 1:
            total_bf16 = sum(peak['bf16_tflops'] for _, peak in devices)
            print(f"\nTotal Cluster BF16 Peak: {total_bf16:.1f} TFLOPs/s ({total_bf16/1000:.2f} PFLOPs/s)")

    elif args.device:
        backend, device_id = args.device.split(":")
        device_id = int(device_id)

        if backend == "cuda":
            info = get_cuda_device_info(device_id)
        elif backend == "musa":
            info = get_musa_device_info(device_id)
        else:
            print(f"Unknown backend: {backend}")
            return

        if info is None:
            print(f"Device {args.device} not found or not available.")
            return

        peak = calculate_peak_flops(info)
        print_device_info(info, peak)

        if args.calculate_mfu is not None:
            mfu = calculate_mfu(args.calculate_mfu, peak[precision_key])
            print(f"\nMFU Calculation:")
            print(f"  Actual: {args.calculate_mfu:.2f} TFLOPs/s")
            print(f"  Peak:   {peak[precision_key]:.1f} TFLOPs/s ({args.precision})")
            print(f"  MFU:    {mfu:.2f}%")

    else:
        # Auto-detect first available device
        devices = get_all_devices()
        if not devices:
            print("No CUDA or MUSA devices found.")
            print("\nTip: Install torch with CUDA or MUSA support.")
            return

        info, peak = devices[0]
        print_device_info(info, peak)

        if args.calculate_mfu is not None:
            mfu = calculate_mfu(args.calculate_mfu, peak[precision_key])
            print(f"\nMFU Calculation:")
            print(f"  Actual: {args.calculate_mfu:.2f} TFLOPs/s")
            print(f"  Peak:   {peak[precision_key]:.1f} TFLOPs/s ({args.precision})")
            print(f"  MFU:    {mfu:.2f}%")


if __name__ == "__main__":
    main()
