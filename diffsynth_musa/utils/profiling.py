# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import os
import time
from datetime import datetime
from pathlib import Path
import json

import torch

# Detect backend: MUSA or CUDA
try:
    import torch_musa
    _IS_MUSA = True
except ImportError:
    _IS_MUSA = False

def _configure_musa_kineto(save_dir):
    """Keep MUSA activity records while collecting Python stacks.

    MUSA 5.3.0 uses a 128 MiB device activity buffer by default. A training
    step with ``with_stack=True`` can fill that buffer with host-side records
    before Kineto flushes the kernel records. The config is read by Kineto
    when the profiler starts, so set it immediately before constructing the
    profiler and leave an explicitly supplied config untouched.
    """
    if not _IS_MUSA or os.getenv("KINETO_CONFIG"):
        return

    config_path = Path(save_dir) / ".kineto_musa.conf"
    if not config_path.exists():
        config_path.write_text("ACTIVITIES_MAX_GPU_BUFFER_SIZE_MB=1024\n")
    os.environ["KINETO_CONFIG"] = str(config_path)

@contextlib.contextmanager
def maybe_enable_profiling(args, global_step):
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    #add tarce related centext: renll
    on_demand_profiling = int(os.getenv("KINETO_USE_DAEMON", 0))
    if on_demand_profiling == 1:
        training_job_path = os.getenv("TRAINING_JOB_PATH", "/path/to/training_job")
        rank_pid_relaion_dir = os.getenv("RANK_PID_RELAION_DIR", "rank_pid_relaion_dir")
        job_id = os.getenv("MCCFLOW_JOB_ID", "default-job-id")
        rank_full_path = "{}/{}/{}".format(training_job_path, rank_pid_relaion_dir, job_id)
        Path(rank_full_path).mkdir(parents=True, exist_ok=True)

        rank_pid_relaion_map = {
            "rank": rank,
            "world_size": world_size,
            "pid": os.getpid(),
        }
        rank_file = rank_full_path + "/rank" + str(rank)
        with open(rank_file, "w+") as f:
            json.dump(rank_pid_relaion_map, f)
    # get user defined profiler settings
    enable_profiling = int(getattr(args, "enable_profiling", False))
    # Fetch profiler-related environment settings.
    warmup_steps = int(os.getenv("PROFILER_WARMUP_STEPS", "3"))
    active_steps = int(os.getenv("PROFILER_ACTIVE_STEPS", "3"))
    repeat_num = int(os.getenv("PROFILER_REPEAT_NUM", "0"))
    profile_freq = int(os.getenv("PROFILER_FREQ", "10"))
    current_time = datetime.now().strftime("%Y.%m.%d-%H:%M:%S")
    save_dir = os.getenv("PROFILER_SAVE_DIR", f"./profiler_result/{current_time}")
    record_shapes = int(os.getenv("PROFILER_RECORD_SHAPES", 1))
    profile_memory = int(os.getenv("PROFILER_PROFILE_MEMORY", 0))
    with_stack = int(os.getenv("PROFILER_WITH_STACK", 1))
    with_modules = int(os.getenv("PROFILER_WITH_MODULES", 1))

    if enable_profiling:
        def trace_handler(prof):
            curr_trace_dir_name = "iteration_" + str(prof.step_num)
            curr_trace_dir = os.path.join(save_dir, curr_trace_dir_name)
            if not os.path.exists(curr_trace_dir):
                os.makedirs(curr_trace_dir, exist_ok=True)
            curr_trace_path = os.path.join(curr_trace_dir, f"rank{rank}.{int(time.time()*1000)}.pt.trace.json")
            prof.export_chrome_trace(curr_trace_path)

        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)

        _configure_musa_kineto(save_dir)

        # warmup, active = WARMUP, 1
        wait = profile_freq - (active_steps + warmup_steps)
        assert (
            wait >= 0
        ), "profile_freq must be greater than or equal to warmup + active"
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.MUSA if _IS_MUSA else torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(wait=wait, warmup=warmup_steps, active=active_steps, repeat=repeat_num),
            on_trace_ready=trace_handler,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            with_stack=with_stack,
            with_modules=with_modules,
        ) as torch_profiler:
            # Keep trace directory numbering aligned with resumed training.
            torch_profiler.step_num = global_step
            yield torch_profiler
    else:
        yield None
