"""
Training Profiler for DiffSynth-Studio

Supports both NVIDIA CUDA and Moore Threads MUSA backends.
Generates TensorBoard-compatible trace files for performance analysis.

Usage:
    # Profile a training run with accelerate
    accelerate launch --num_processes 1 tools/profile_training.py \\
        --train_script examples/flux/model_training/train.py \\
        --dataset_base_path data/dataset \\
        --dataset_metadata_path data/dataset/metadata.csv \\
        --model_id_with_origin_paths "model_id:*.safetensors" \\
        --lora_base_model "dit" \\
        --task "sft"

    # Or set environment variables and run your training script directly
    export ENABLE_PROFILER=1
    export PROFILER_WAIT_STEPS=2
    export PROFILER_WARMUP_STEPS=3
    export PROFILER_ACTIVE_STEPS=1
    accelerate launch your_train_script.py ...

    # View results with TensorBoard
    tensorboard --logdir=./profiler_logs

Output:
    - TensorBoard trace files in ./profiler_logs/
    - Summary statistics printed to console
"""

import os
import sys
import argparse
import time
import json
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager

import torch


def detect_device_type():
    """Detect available device type (musa or cuda)."""
    try:
        import torch_musa
        if torch.musa.is_available():
            return "musa"
    except ImportError:
        pass

    if torch.cuda.is_available():
        return "cuda"

    raise RuntimeError("No GPU device available (neither MUSA nor CUDA)")


def get_profiler_activity(device_type):
    """Get the appropriate ProfilerActivity for the device type."""
    if device_type == "musa":
        try:
            import torch_musa
            # MUSA uses ProfilerActivity.MUSA
            return torch.profiler.ProfilerActivity.MUSA
        except (ImportError, AttributeError):
            print("Warning: torch_musa not available or ProfilerActivity.MUSA not supported")
            return torch.profiler.ProfilerActivity.CPU
    else:
        return torch.profiler.ProfilerActivity.CUDA


def get_sync_function(device_type):
    """Get the appropriate synchronize function for the device type."""
    if device_type == "musa":
        return torch.musa.synchronize
    else:
        return torch.cuda.synchronize


def get_device_name(device_type, device_id=0):
    """Get device name for logging."""
    try:
        if device_type == "musa":
            return torch.musa.get_device_name(device_id)
        else:
            return torch.cuda.get_device_name(device_id)
    except:
        return f"{device_type}:{device_id}"


@contextmanager
def create_profiler(
    device_type="cuda",
    wait_steps=2,
    warmup_steps=3,
    active_steps=1,
    repeat=1,
    output_dir="./profiler_logs",
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
    with_flops=True,
    tensorboard_format=True,
):
    """
    Create a PyTorch profiler context manager.

    Args:
        device_type: "cuda" or "musa"
        wait_steps: Steps to wait before profiling
        warmup_steps: Warmup steps before active profiling
        active_steps: Number of steps to actively profile
        repeat: Number of profiling cycles (0 = infinite)
        output_dir: Directory to save trace files
        record_shapes: Record tensor shapes
        profile_memory: Profile memory usage
        with_stack: Record stack traces
        with_flops: Estimate FLOPs
    """
    device_type = device_type.lower()

    # Get appropriate activity type
    gpu_activity = get_profiler_activity(device_type)

    activities = [
        torch.profiler.ProfilerActivity.CPU,
        gpu_activity,
    ]

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    current_time = datetime.now().strftime("%Y.%m.%d-%H.%M.%S")

    # Print summary function (shared by both handlers)
    def print_summary(prof):
        step_num = prof.step_num
        print("\n" + "=" * 60)
        print(f"[Profiler] Step {step_num} Summary")
        print("=" * 60)

        key_averages = prof.key_averages()
        sorted_by_cpu = sorted(key_averages, key=lambda x: x.cpu_time_total, reverse=True)[:10]

        print("\nTop 10 operations by CPU time:")
        print(f"{'Operation':<40} {'CPU Time (ms)':<15} {'Calls':<10}")
        print("-" * 65)
        for item in sorted_by_cpu:
            print(f"{item.key[:38]:<40} {item.cpu_time_total/1000:<15.2f} {item.count:<10}")

        # GPU time if available
        if device_type == "cuda":
            sorted_by_cuda = sorted(key_averages, key=lambda x: getattr(x, 'cuda_time_total', 0), reverse=True)[:10]
            if any(getattr(x, 'cuda_time_total', 0) > 0 for x in sorted_by_cuda):
                print("\nTop 10 operations by GPU time:")
                print(f"{'Operation':<40} {'GPU Time (ms)':<15} {'Calls':<10}")
                print("-" * 65)
                for item in sorted_by_cuda:
                    cuda_time = getattr(item, 'cuda_time_total', 0)
                    if cuda_time > 0:
                        print(f"{item.key[:38]:<40} {cuda_time/1000:<15.2f} {item.count:<10}")
        elif device_type == "musa":
            sorted_by_musa = sorted(key_averages, key=lambda x: getattr(x, 'musa_time_total', 0), reverse=True)[:10]
            if any(getattr(x, 'musa_time_total', 0) > 0 for x in sorted_by_musa):
                print("\nTop 10 operations by MUSA time:")
                print(f"{'Operation':<40} {'MUSA Time (ms)':<15} {'Calls':<10}")
                print("-" * 65)
                for item in sorted_by_musa:
                    musa_time = getattr(item, 'musa_time_total', 0)
                    if musa_time > 0:
                        print(f"{item.key[:38]:<40} {musa_time/1000:<15.2f} {item.count:<10}")
        print("=" * 60)

    # Choose trace handler based on format
    if tensorboard_format:
        # Use PyTorch built-in TensorBoard handler
        # Note: tensorboard_trace_handler automatically creates plugins/profile/<worker_name>/ structure
        import socket
        log_dir = str(output_path)  # Just pass the base log_dir, handler creates the rest

        def trace_handler(prof):
            # Use built-in tensorboard trace handler
            tb_handler = torch.profiler.tensorboard_trace_handler(
                log_dir,
                worker_name=f"{socket.gethostname()}_{os.getpid()}",
                use_gzip=True,
            )
            tb_handler(prof)
            print_summary(prof)
    else:
        # Custom trace handler with step_X/rankY.json format
        def trace_handler(prof):
            rank = 0
            if torch.distributed.is_initialized():
                rank = torch.distributed.get_rank()

            step_num = prof.step_num
            trace_dir = output_path / f"step_{step_num}"
            trace_dir.mkdir(parents=True, exist_ok=True)
            trace_file = trace_dir / f"rank{rank}_{current_time}.json"

            print(f"\n[Profiler] Exporting trace for step {step_num} to {trace_file}")
            start_time = time.monotonic()
            prof.export_chrome_trace(str(trace_file))
            elapsed = time.monotonic() - start_time
            print(f"[Profiler] Trace exported in {elapsed:.2f} seconds")

            print_summary(prof)

    print(f"\n[Profiler] Starting profiler")
    print(f"[Profiler] Device: {device_type}")
    print(f"[Profiler] Device Name: {get_device_name(device_type)}")
    print(f"[Profiler] Schedule: wait={wait_steps}, warmup={warmup_steps}, active={active_steps}, repeat={repeat}")
    print(f"[Profiler] Output directory: {output_path}")
    print(f"[Profiler] Activities: {[a.name for a in activities]}")

    profiler = torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=wait_steps,
            warmup=warmup_steps,
            active=active_steps,
            repeat=repeat,
        ),
        on_trace_ready=trace_handler,
        record_shapes=record_shapes,
        profile_memory=profile_memory,
        with_stack=with_stack,
        with_flops=with_flops,
    )

    yield profiler


def wrap_training_function(profiler, training_fn, sync_fn):
    """
    Wrap a training function with profiler step calls.

    Usage:
        with create_profiler(...) as prof:
            for data in dataloader:
                # ... training step ...
                prof.step()  # Important!
    """
    def wrapped(*args, **kwargs):
        result = training_fn(*args, **kwargs)
        profiler.step()
        return result

    return wrapped


class ProfilerWrapper:
    """
    Wrapper class to integrate profiler with existing training loops.

    Usage in runner.py or training script:

        profiler_wrapper = ProfilerWrapper(device_type="musa")
        with profiler_wrapper.profiler:
            for step, data in enumerate(dataloader):
                with accelerator.accumulate(model):
                    optimizer.zero_grad()
                    loss = model(data)
                    accelerator.backward(loss)
                    optimizer.step()
                    profiler_wrapper.step()  # Call this after each step
    """

    def __init__(
        self,
        device_type=None,
        wait_steps=2,
        warmup_steps=3,
        active_steps=1,
        repeat=1,
        output_dir="./profiler_logs",
        **kwargs
    ):
        self.device_type = device_type or detect_device_type()
        self.wait_steps = wait_steps
        self.warmup_steps = warmup_steps
        self.active_steps = active_steps
        self.repeat = repeat
        self.output_dir = output_dir
        self.kwargs = kwargs
        self.profiler = None
        self._step_count = 0

    def __enter__(self):
        self._context = create_profiler(
            device_type=self.device_type,
            wait_steps=self.wait_steps,
            warmup_steps=self.warmup_steps,
            active_steps=self.active_steps,
            repeat=self.repeat,
            output_dir=self.output_dir,
            **self.kwargs
        )
        self.profiler = self._context.__enter__()
        return self

    def __exit__(self, *args):
        if self._context:
            self._context.__exit__(*args)

    def step(self):
        """Call after each training step."""
        if self.profiler:
            self.profiler.step()
            self._step_count += 1

    @property
    def sync_fn(self):
        """Get the synchronize function for the device."""
        return get_sync_function(self.device_type)


def profile_from_env():
    """
    Create profiler from environment variables.
    Useful for on-demand profiling without code changes.

    Environment variables:
        ENABLE_PROFILER: Set to 1 to enable profiling
        PROFILER_WAIT_STEPS: Steps to wait (default: 2)
        PROFILER_WARMUP_STEPS: Warmup steps (default: 3)
        PROFILER_ACTIVE_STEPS: Active profiling steps (default: 1)
        PROFILER_REPEAT_NUM: Number of cycles (default: 1)
        PROFILER_SAVE_DIR: Output directory (default: ./profiler_logs)
        PROFILER_RECORD_SHAPES: Record shapes (default: 1)
        PROFILER_PROFILE_MEMORY: Profile memory (default: 1)
        PROFILER_WITH_STACK: Record stack traces (default: 1)
        PROFILER_WITH_FLOPS: Estimate FLOPs (default: 1)
        PROFILER_TENSORBOARD_FORMAT: Use TensorBoard format (default: 1)
    """
    enable_profiling = int(os.getenv("ENABLE_PROFILER", 0))

    if not enable_profiling:
        return None

    device_type = detect_device_type()

    wait_steps = int(os.getenv("PROFILER_WAIT_STEPS", 2))
    warmup_steps = int(os.getenv("PROFILER_WARMUP_STEPS", 3))
    active_steps = int(os.getenv("PROFILER_ACTIVE_STEPS", 1))
    repeat = int(os.getenv("PROFILER_REPEAT_NUM", 1))
    output_dir = os.getenv("PROFILER_SAVE_DIR", "./profiler_logs")
    record_shapes = int(os.getenv("PROFILER_RECORD_SHAPES", 1)) == 1
    profile_memory = int(os.getenv("PROFILER_PROFILE_MEMORY", 1)) == 1
    with_stack = int(os.getenv("PROFILER_WITH_STACK", 1)) == 1
    with_flops = int(os.getenv("PROFILER_WITH_FLOPS", 1)) == 1
    tensorboard_format = int(os.getenv("PROFILER_TENSORBOARD_FORMAT", 1)) == 1

    return ProfilerWrapper(
        device_type=device_type,
        wait_steps=wait_steps,
        warmup_steps=warmup_steps,
        active_steps=active_steps,
        repeat=repeat,
        output_dir=output_dir,
        record_shapes=record_shapes,
        profile_memory=profile_memory,
        with_stack=with_stack,
        with_flops=with_flops,
        tensorboard_format=tensorboard_format,
    )


# Example: Modified launch_training_task with profiler support
def launch_training_task_with_profiler(
    accelerator,
    dataset,
    model,
    model_logger,
    learning_rate=1e-5,
    weight_decay=1e-2,
    num_workers=1,
    save_steps=None,
    num_epochs=1,
    args=None,
    profiler_wrapper=None,
):
    """
    Training task launcher with optional profiler support.

    This is an example of how to integrate profiling into training.
    You can modify the actual runner.py to include this pattern.
    """
    from tqdm import tqdm

    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs

    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers)
    model.to(device=accelerator.device)
    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)

    # Get sync function based on device
    device_type = "musa" if hasattr(torch, 'musa') and torch.musa.is_available() else "cuda"
    sync_fn = get_sync_function(device_type)

    # Determine if we should use profiler
    use_profiler = profiler_wrapper is not None or int(os.getenv("ENABLE_PROFILER", 0)) == 1

    if use_profiler:
        profiler_wrapper = profiler_wrapper or profile_from_env()

    context = profiler_wrapper if profiler_wrapper else None

    with context or contextlib.nullcontext():
        for epoch_id in range(num_epochs):
            for data in tqdm(dataloader):
                with accelerator.accumulate(model):
                    sync_fn()  # Sync before timing
                    optimizer.zero_grad()

                    if dataset.load_from_cache:
                        loss = model({}, inputs=data)
                    else:
                        loss = model(data)

                    accelerator.backward(loss)
                    optimizer.step()
                    model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
                    scheduler.step()

                    # Important: step the profiler
                    if profiler_wrapper:
                        profiler_wrapper.step()

            if save_steps is None:
                model_logger.on_epoch_end(accelerator, model, epoch_id)

    model_logger.on_training_end(accelerator, model, save_steps)

def analyze_trace_file(trace_path):
    """Analyze a trace JSON file and print statistics."""
    import json
    from collections import defaultdict

    print(f"\nLoading trace file: {trace_path}")

    with open(trace_path, 'r') as f:
        data = json.load(f)

    events = data.get('traceEvents', [])

    print(f"\n{'='*60}")
    print("Trace File Summary")
    print(f"{'='*60}")

    # Device info
    if 'deviceProperties' in data:
        print(f"\n=== GPUs ({len(data['deviceProperties'])} devices) ===")
        for dev in data['deviceProperties'][:4]:
            print(f"  GPU {dev['id']}: {dev['name']}, {dev['totalGlobalMem']//1024**3}GB")

    # Categories
    categories = defaultdict(lambda: {'count': 0, 'total_dur': 0})
    kernel_ops = []
    memory_ops = []
    mccl_ops = []

    for event in events:
        cat = event.get('cat', 'unknown')
        dur = event.get('dur', 0)
        name = event.get('name', '')

        categories[cat]['count'] += 1
        categories[cat]['total_dur'] += dur

        if 'kernel' in cat.lower() or 'Kernel' in cat:
            kernel_ops.append((name[:60], dur))

        if 'memcpy' in name.lower() or 'Memcpy' in cat:
            memory_ops.append((name[:60], dur))

        if 'mccl' in name.lower():
            mccl_ops.append((name[:60], dur))

    # Print categories
    print(f"\n=== Event Categories ({len(categories)} total) ===")
    sorted_cats = sorted(categories.items(), key=lambda x: x[1]['total_dur'], reverse=True)[:10]
    print(f"{'Category':<25} {'Count':>10} {'Duration':>15}")
    print("-" * 55)
    for cat, stats in sorted_cats:
        print(f"{cat:<25} {stats['count']:>10} {stats['total_dur']/1000:>12.2f} ms")

    # Kernel ops
    if kernel_ops:
        print(f"\n=== Top GPU Kernels ({len(kernel_ops)} total) ===")
        kernel_ops.sort(key=lambda x: x[1], reverse=True)
        for name, dur in kernel_ops[:5]:
            print(f"  {name}: {dur/1000:.2f} ms")

    # MCCL ops
    if mccl_ops:
        print(f"\n=== MCCL Communication ({len(mccl_ops)} ops) ===")
        mccl_ops.sort(key=lambda x: x[1], reverse=True)
        total_mccl = sum(x[1] for x in mccl_ops)
        print(f"  Total MCCL time: {total_mccl/1000:.2f} ms")
        for name, dur in mccl_ops[:5]:
            print(f"  {name}: {dur/1000:.2f} ms")

    # Memory ops
    if memory_ops:
        print(f"\n=== Memory Operations ({len(memory_ops)} total) ===")
        memory_ops.sort(key=lambda x: x[1], reverse=True)
        total_mem = sum(x[1] for x in memory_ops)
        print(f"  Total memory transfer: {total_mem/1000:.2f} ms")
        for name, dur in memory_ops[:5]:
            print(f"  {name}: {dur/1000:.2f} ms")

    # Step times
    step_times = []
    for event in events:
        if 'ProfilerStep' in event.get('name', ''):
            step_times.append(event.get('dur', 0))

    if step_times:
        print(f"\n=== Training Step Performance ===")
        print(f"  Steps profiled: {len(step_times)}")
        print(f"  Average step time: {sum(step_times)/len(step_times)/1000:.2f} ms")
        print(f"  Min step time: {min(step_times)/1000:.2f} ms")
        print(f"  Max step time: {max(step_times)/1000:.2f} ms")

    print(f"\n{'='*60}")


if __name__ == "__main__":
    import contextlib

    parser = argparse.ArgumentParser(description="Training Profiler for DiffSynth-Studio")
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "musa"],
                        help="Device type (auto-detected if not specified)")
    parser.add_argument("--wait", type=int, default=2, help="Wait steps before profiling")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup steps")
    parser.add_argument("--active", type=int, default=1, help="Active profiling steps")
    parser.add_argument("--repeat", type=int, default=1, help="Number of profiling cycles")
    parser.add_argument("--output", type=str, default="./profiler_logs", help="Output directory")
    parser.add_argument("--demo", action="store_true", help="Run a demo profiling session")
    parser.add_argument("--analyze", type=str, default=None, help="Analyze existing trace files (path to profiler log dir)")

    args = parser.parse_args()

    # Handle analyze mode
    if args.analyze:
        from pathlib import Path
        analyze_path = Path(args.analyze)
        if analyze_path.is_file() and analyze_path.suffix == '.json':
            # Direct trace file
            analyze_trace_file(str(analyze_path))
        elif analyze_path.is_dir():
            # Find trace files in directory
            trace_files = list(analyze_path.rglob("*.json")) + list(analyze_path.rglob("*.json.gz"))
            if trace_files:
                # Use the largest/most recent file
                trace_file = max(trace_files, key=lambda x: x.stat().st_size)
                print(f"Found {len(trace_files)} trace files, analyzing: {trace_file}")
                if trace_file.suffix == '.gz':
                    import gzip
                    import tempfile
                    print("Decompressing gzipped trace...")
                    with gzip.open(trace_file, 'rt') as f:
                        data = json.load(f)
                    temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False)
                    json.dump(data, temp_file)
                    temp_file.close()
                    analyze_trace_file(temp_file.name)
                    os.unlink(temp_file.name)
                else:
                    analyze_trace_file(str(trace_file))
            else:
                print(f"No trace files found in {analyze_path}")
        else:
            print(f"Path not found: {analyze_path}")
        exit(0)

    # Detect or use specified device
    device_type = args.device if args.device else detect_device_type()
    print(f"Using device: {device_type}")
    print(f"Device name: {get_device_name(device_type)}")

    if args.demo:
        # Run a simple demo
        print("\n" + "=" * 60)
        print("Running Demo Profiling Session")
        print("=" * 60)

        if device_type == "musa":
            import torch_musa
            device = torch.device("musa:0")
        else:
            device = torch.device("cuda:0")

        sync_fn = get_sync_function(device_type)

        # Simple model for demo
        model = torch.nn.Linear(1024, 1024).to(device)
        optimizer = torch.optim.Adam(model.parameters())

        with create_profiler(
            device_type=device_type,
            wait_steps=args.wait,
            warmup_steps=args.warmup,
            active_steps=args.active,
            repeat=args.repeat,
            output_dir=args.output,
        ) as prof:
            for step in range(args.wait + args.warmup + args.active + 2):
                x = torch.randn(32, 1024, device=device)
                y = model(x)
                loss = y.sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                sync_fn()
                prof.step()
                print(f"Step {step} completed")

        print(f"\nDemo completed! View results with:")
        print(f"  tensorboard --logdir={args.output}")
    else:
        print("\nUsage:")
        print("  1. Set environment variables and run your training:")
        print("     export ENABLE_PROFILER=1")
        print("     export PROFILER_WAIT_STEPS=2")
        print("     export PROFILER_WARMUP_STEPS=3")
        print("     export PROFILER_ACTIVE_STEPS=1")
        print("     accelerate launch your_train_script.py ...")
        print()
        print("  2. Or run a demo:")
        print("     python tools/profile_training.py --demo")
        print()
        print("  3. Analyze trace files directly:")
        print("     python tools/profile_training.py --analyze ./profiler_logs/your_run")
        print()
        print("  4. View in TensorBoard:")
        print("     tensorboard --logdir=./profiler_logs")


