"""
/***************************************************************************************************
 * Copyright (c) 2025 - 2026 Moore Threads Technology Co., Ltd. ("Moore Threads").
 * All rights reserved. SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
"""

import enum
import os
import warnings
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from typing import *

import torch
import torch.nn as nn
import torch.fx.traceback as fx_traceback
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    ActivationWrapper,
    CheckpointImpl,
)
from torch.distributed.utils import _pack_kwargs, _replace_by_prefix, _unpack_kwargs
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten
from torch.utils.checkpoint import (
    SAC_IGNORED_OPS,
    CheckpointPolicy,
    SelectiveCheckpointContext,
    _is_compiling,
    _maybe_detach,
    _policy_from_bool,
    _VersionWrapper,
)
from torch.utils.checkpoint import checkpoint as torch_utils_checkpoint
from torch.utils.checkpoint import noop_context_fn


class HybridCheckpointPolicy(enum.Enum):
    """
    Enum for specifying the policy for checkpointing during backpropagation.

    The following policies are supported:

    - ``{MUST,PREFER}_SAVE``: The operation's output will be saved during the forward
      pass and will not be recomputed during the backward pass
    - ``{MUST,PREFER}_RECOMPUTE``: The operation's output will not be saved during the
      forward pass and will be recomputed during the backward pass

    Use ``MUST_*`` over ``PREFER_*`` to indicate that the policy should not be overridden
    by other subsystems like `torch.compile`.

    .. note::
        A policy function that always returns ``PREFER_RECOMPUTE`` is
        equivalent to vanilla checkpointing.

        A policy function that returns ``PREFER_SAVE`` every op is
        NOT equivalent to not using checkpointing. Using such a policy would
        save additional tensors not limited to ones that are actually needed for
        gradient computation.
    """

    MUST_SAVE = 0
    PREFER_SAVE = 1
    MUST_RECOMPUTE = 2
    PREFER_RECOMPUTE = 3
    MUST_SAVE_OFFLOAD = 4


HYBRID_OFFLOAD_HANDLER = None

_HYBRID_DISPATCH_DEBUG_ENABLED = (
    os.environ.get("HYBRID_CHECKPOINT_DEBUG_DISPATCH", "0") == "1"
)
_HYBRID_DISPATCH_DEBUG_DUMPED = False
_HYBRID_DISPATCH_COUNTS = defaultdict(int)


def _record_hybrid_dispatch(phase, func, args, kwargs, is_compiling):
    if not _HYBRID_DISPATCH_DEBUG_ENABLED or _HYBRID_DISPATCH_DEBUG_DUMPED:
        return

    tensor_label = "no_tensor"
    leaves, _ = tree_flatten((args, kwargs))
    for leaf in leaves:
        if isinstance(leaf, torch.Tensor):
            tensor_label = f"{type(leaf).__name__}@{leaf.device.type}"
            break

    stage = "compiling" if is_compiling else "runtime"
    _HYBRID_DISPATCH_COUNTS[(phase, stage, str(func), tensor_label)] += 1


def _dump_hybrid_dispatch_diagnostics():
    global _HYBRID_DISPATCH_DEBUG_DUMPED

    if not _HYBRID_DISPATCH_DEBUG_ENABLED or _HYBRID_DISPATCH_DEBUG_DUMPED:
        return
    _HYBRID_DISPATCH_DEBUG_DUMPED = True

    is_main_process = (
        not torch.distributed.is_available()
        or not torch.distributed.is_initialized()
        or torch.distributed.get_rank() == 0
    )
    if is_main_process:
        print("[HybridDispatch] first completed backward diagnostics:")
        if not _HYBRID_DISPATCH_COUNTS:
            print("[HybridDispatch] no dispatch calls recorded")
        for (phase, stage, func, tensor_label), count in sorted(
            _HYBRID_DISPATCH_COUNTS.items()
        ):
            print(
                f"[HybridDispatch][{phase}][{stage}] "
                f"{func} {tensor_label} count={count}"
            )

    _HYBRID_DISPATCH_COUNTS.clear()


@dataclass(frozen=True)
class HybridOffloadEntry:
    func: Any
    storage_index: int


@dataclass
class HybridOffloadBuffer:
    buffer: torch.Tensor
    bucket_bytes: int
    dtype: torch.dtype
    buffer_id: int


@dataclass
class HybridOffloadTensorState:
    device: torch.device
    shape: torch.Size
    dtype: torch.dtype
    layout: torch.layout
    numel: int
    buffer_id: Optional[int] = None
    bucket_bytes: Optional[int] = None
    cpu_backup: Optional[torch.Tensor] = None

    def is_pinned(self) -> bool:
        if self.cpu_backup is not None:
            return self.cpu_backup.is_pinned()
        return self.buffer_id is not None


class HybridOffloadHandler:
    def __init__(
        self,
        num_layers: int,
        offload_bucket_bytes: Optional[Union[int, Sequence[int]]] = None,
        offload_dynamic_bucket_granularity_bytes: int = 2 * 1024 * 1024,
        offload_bucket_log_interval: Optional[int] = None,
        offload_slot_bytes: Optional[int] = None,
        offload_slot_grow_factor: Optional[float] = None,
        offload_slot_log_interval: Optional[int] = None,
    ):
        self._should_offload = False
        self.current_layer = 0
        # TODO(mingyuan.wang): `num_layers` is currently only kept as a legacy
        # initialization/configuration invariant and is not used by the core
        # offload or slot-pool runtime logic. Revisit whether it should be
        # removed entirely or restored for stronger layer-boundary checks.
        self.num_layers = num_layers

        self.storages: List[Dict[Any, List[Any]]] = []
        self.offload_infos: List[List[HybridOffloadEntry]] = []
        self.tensor_refs: List[List[torch.Tensor]] = []

        self.offload_bucket_bytes: Optional[Tuple[int, ...]] = None
        self.offload_dynamic_bucket_granularity_bytes: int = (
            2 * 1024 * 1024
        )
        self.offload_bucket_log_interval: Optional[int] = None
        self.bucket_free_lists: Dict[
            Tuple[torch.dtype, int], List[HybridOffloadBuffer]
        ] = defaultdict(list)
        self.bucket_buffers_by_id: Dict[int, HybridOffloadBuffer] = {}
        self.bucket_inflight_buffer_ids: Set[int] = set()
        self.next_bucket_buffer_id = 0
        self.completed_steps = 0
        self.bucket_allocations = 0
        self.bucket_hits = 0
        self.bucket_fallbacks = 0
        self.bucket_fallback_reasons: Dict[str, int] = defaultdict(int)
        self.bucket_pinned_cpu_tensor_allocations = 0
        self.bucket_pinned_cpu_bytes_allocated = 0
        self._reset_step_bucket_stats()

        self.main_stream = torch.musa.current_stream()
        self.d2h_stream = torch.musa.Stream()
        self.h2d_stream = torch.musa.Stream()
        self.configure_bucket_pool(
            offload_bucket_bytes=offload_bucket_bytes,
            offload_dynamic_bucket_granularity_bytes=(
                offload_dynamic_bucket_granularity_bytes
            ),
            offload_bucket_log_interval=offload_bucket_log_interval,
            offload_slot_bytes=offload_slot_bytes,
            offload_slot_grow_factor=offload_slot_grow_factor,
            offload_slot_log_interval=offload_slot_log_interval,
        )

    def set_offload(self, offload: bool):
        self._should_offload = offload

    def reset(self):
        # Step-local checkpoint metadata can be dropped after backward, but the
        # persistent pinned bucket pool must survive across steps to avoid
        # reallocating pinned memory for variable-length activations.
        self.current_layer = 0
        self.storages = []
        self.tensor_refs = []
        self.offload_infos = []

    @staticmethod
    def _normalize_bucket_bytes_config(
        offload_bucket_bytes: Optional[Union[int, Sequence[int]]]
    ) -> Optional[Tuple[int, ...]]:
        if offload_bucket_bytes is None:
            return None

        if isinstance(offload_bucket_bytes, int):
            bucket_values = [offload_bucket_bytes]
        else:
            bucket_values = [int(bucket_bytes) for bucket_bytes in offload_bucket_bytes]

        assert len(bucket_values) > 0, "offload_bucket_bytes must not be empty"
        for bucket_bytes in bucket_values:
            assert bucket_bytes > 0, "offload_bucket_bytes must contain positive values"

        return tuple(sorted(set(bucket_values)))

    def configure_bucket_pool(
        self,
        offload_bucket_bytes: Optional[Union[int, Sequence[int]]] = None,
        offload_dynamic_bucket_granularity_bytes: Optional[int] = None,
        offload_bucket_log_interval: Optional[int] = None,
        offload_slot_bytes: Optional[int] = None,
        offload_slot_grow_factor: Optional[float] = None,
        offload_slot_log_interval: Optional[int] = None,
    ):
        if offload_bucket_bytes is None and offload_slot_bytes is not None:
            warnings.warn(
                "`offload_slot_bytes` is deprecated; use `offload_bucket_bytes` "
                "with an explicit bucket list instead.",
                stacklevel=2,
            )
            offload_bucket_bytes = (int(offload_slot_bytes),)
        if offload_slot_grow_factor is not None:
            warnings.warn(
                "`offload_slot_grow_factor` is ignored by the bucketed pinned "
                "pool implementation.",
                stacklevel=2,
            )
        if offload_bucket_log_interval is None and offload_slot_log_interval is not None:
            warnings.warn(
                "`offload_slot_log_interval` is deprecated; use "
                "`offload_bucket_log_interval` instead.",
                stacklevel=2,
            )
            offload_bucket_log_interval = offload_slot_log_interval

        normalized_bucket_bytes = self._normalize_bucket_bytes_config(
            offload_bucket_bytes
        )
        if offload_dynamic_bucket_granularity_bytes is not None:
            assert (
                offload_dynamic_bucket_granularity_bytes > 0
            ), "offload_dynamic_bucket_granularity_bytes must be > 0"
        if offload_bucket_log_interval is not None:
            assert (
                offload_bucket_log_interval > 0
            ), "offload_bucket_log_interval must be > 0"

        if self.bucket_buffers_by_id and (
            (
                normalized_bucket_bytes is not None
                and normalized_bucket_bytes != self.offload_bucket_bytes
            )
            or (
                offload_dynamic_bucket_granularity_bytes is not None
                and offload_dynamic_bucket_granularity_bytes
                != self.offload_dynamic_bucket_granularity_bytes
            )
        ):
            warnings.warn(
                "Changing hybrid offload bucket config after buffers were created "
                "only affects future bucket selection and new buffers.",
                stacklevel=2,
            )

        if normalized_bucket_bytes is not None:
            self.offload_bucket_bytes = normalized_bucket_bytes
        if offload_dynamic_bucket_granularity_bytes is not None:
            self.offload_dynamic_bucket_granularity_bytes = int(
                offload_dynamic_bucket_granularity_bytes
            )
        if offload_bucket_log_interval is not None:
            self.offload_bucket_log_interval = int(offload_bucket_log_interval)

    def configure_slot_pool(self, *args, **kwargs):
        self.configure_bucket_pool(*args, **kwargs)

    def clear_bucket_pool(self):
        self.bucket_free_lists = defaultdict(list)
        self.bucket_buffers_by_id = {}
        self.bucket_inflight_buffer_ids = set()
        self.next_bucket_buffer_id = 0
        self.completed_steps = 0
        self.bucket_allocations = 0
        self.bucket_hits = 0
        self.bucket_fallbacks = 0
        self.bucket_fallback_reasons = defaultdict(int)
        self.bucket_pinned_cpu_tensor_allocations = 0
        self.bucket_pinned_cpu_bytes_allocated = 0
        self._reset_step_bucket_stats()

    def clear_slot_pool(self):
        self.clear_bucket_pool()

    def _reset_step_bucket_stats(self):
        self.step_bucket_allocations = 0
        self.step_bucket_hits = 0
        self.step_bucket_fallbacks = 0
        self.step_bucket_fallback_reasons = defaultdict(int)

    @staticmethod
    def _format_mib(capacity_bytes: int) -> str:
        return f"{capacity_bytes / (1024 * 1024):.1f}MiB"

    @staticmethod
    def _format_gib(capacity_bytes: int) -> str:
        return f"{capacity_bytes / (1024 * 1024 * 1024):.4f}GiB"

    def _record_bucket_fallback(self, reason: str):
        self.bucket_fallbacks += 1
        self.step_bucket_fallbacks += 1
        self.bucket_fallback_reasons[reason] += 1
        self.step_bucket_fallback_reasons[reason] += 1

    def _summarize_bucket_pool(self, limit: int = 3) -> str:
        if not self.bucket_buffers_by_id:
            return "none"

        bucket_summary = defaultdict(lambda: {"free": 0, "inflight": 0})
        for (dtype, bucket_bytes), free_buffers in self.bucket_free_lists.items():
            bucket_summary[(dtype, bucket_bytes)]["free"] += len(free_buffers)
        for buffer_id in self.bucket_inflight_buffer_ids:
            bucket_buffer = self.bucket_buffers_by_id[buffer_id]
            bucket_summary[(bucket_buffer.dtype, bucket_buffer.bucket_bytes)][
                "inflight"
            ] += 1

        ordered_buckets = sorted(
            bucket_summary.items(),
            key=lambda item: (
                item[1]["free"] + item[1]["inflight"],
                item[0][1],
                str(item[0][0]),
            ),
            reverse=True,
        )
        parts = []
        for (dtype, bucket_bytes), counts in ordered_buckets[:limit]:
            dtype_name = str(dtype).replace("torch.", "")
            parts.append(
                f"{dtype_name}:{self._format_mib(bucket_bytes)}"
                f"(free={counts['free']},inflight={counts['inflight']})"
            )
        return ", ".join(parts)

    def _collect_live_bucket_pinned_cpu_tensor_stats(self) -> Tuple[int, int]:
        live_bucket_tensor_count = len(self.bucket_buffers_by_id)
        live_bucket_bytes = sum(
            bucket_buffer.bucket_bytes
            for bucket_buffer in self.bucket_buffers_by_id.values()
        )
        return live_bucket_tensor_count, live_bucket_bytes

    def _maybe_print_bucket_stats(self):
        if (
            self.offload_bucket_bytes is None
            or self.offload_bucket_log_interval is None
            or self.offload_bucket_log_interval <= 0
        ):
            return

        if self.completed_steps % self.offload_bucket_log_interval != 0:
            return

        step_total = (
            self.step_bucket_allocations
            + self.step_bucket_hits
        )
        hit_rate = (
            self.step_bucket_hits / step_total
            if step_total > 0
            else 0.0
        )
        total_free_buffers = sum(len(buffers) for buffers in self.bucket_free_lists.values())
        total_inflight_buffers = len(self.bucket_inflight_buffer_ids)
        live_bucket_pinned_tensor_count, live_bucket_pinned_bytes = (
            self._collect_live_bucket_pinned_cpu_tensor_stats()
        )
        fallback_reasons = ", ".join(
            f"{reason}={count}"
            for reason, count in sorted(self.step_bucket_fallback_reasons.items())
        )
        if not fallback_reasons:
            fallback_reasons = "none"
        print(
            "[HybridOffloadHandler] "
            f"step={self.completed_steps} "
            f"bucket_hits={self.step_bucket_hits} "
            f"new_bucket_allocations={self.step_bucket_allocations} "
            f"bucket_fallbacks={self.step_bucket_fallbacks} "
            f"bucket_pool_size={len(self.bucket_buffers_by_id)} "
            f"free_buffers={total_free_buffers} "
            f"inflight_buffers={total_inflight_buffers} "
            f"bucket_hit_rate={hit_rate:.4f} "
            f"live_bucket_pinned_tensors={live_bucket_pinned_tensor_count} "
            f"live_bucket_pinned_bytes={live_bucket_pinned_bytes} "
            f"live_bucket_pinned_mib={self._format_mib(live_bucket_pinned_bytes)} "
            f"live_bucket_pinned_gib={self._format_gib(live_bucket_pinned_bytes)} "
            f"allocated_bucket_pinned_tensors={self.bucket_pinned_cpu_tensor_allocations} "
            f"allocated_bucket_pinned_bytes={self.bucket_pinned_cpu_bytes_allocated} "
            f"allocated_bucket_pinned_mib={self._format_mib(self.bucket_pinned_cpu_bytes_allocated)} "
            f"allocated_bucket_pinned_gib={self._format_gib(self.bucket_pinned_cpu_bytes_allocated)} "
            f"fallback_reasons={fallback_reasons} "
            f"top_buckets={self._summarize_bucket_pool()}"
        )

    @staticmethod
    def _normalize_capacity_bytes(capacity_bytes: int, element_size: int) -> int:
        if capacity_bytes <= 0:
            return 0
        remainder = capacity_bytes % element_size
        if remainder == 0:
            return capacity_bytes
        return capacity_bytes + (element_size - remainder)

    @staticmethod
    def _round_up_to_multiple(value: int, multiple: int) -> int:
        if multiple <= 0:
            return value
        return ((value + multiple - 1) // multiple) * multiple

    @staticmethod
    def _make_cpu_backup(src_tensor, pin_memory=True):
        cpu_backup = torch.empty(
            src_tensor.size(),
            dtype=src_tensor.dtype,
            layout=src_tensor.layout,
            device="cpu",
            pin_memory=pin_memory,
        )
        cpu_backup.copy_(src_tensor, non_blocking=pin_memory)
        return cpu_backup

    @staticmethod
    def _should_use_bucket_buffer(src_tensor, pin_memory: bool) -> bool:
        return pin_memory and src_tensor.layout == torch.strided

    def _select_bucket_bytes(self, required_bytes: int, element_size: int) -> int:
        assert self.offload_bucket_bytes is not None
        for bucket_bytes in self.offload_bucket_bytes:
            normalized_bucket_bytes = self._normalize_capacity_bytes(
                bucket_bytes, element_size
            )
            if normalized_bucket_bytes >= required_bytes:
                return normalized_bucket_bytes

        dynamic_bucket_bytes = self._round_up_to_multiple(
            required_bytes, self.offload_dynamic_bucket_granularity_bytes
        )
        return self._normalize_capacity_bytes(dynamic_bucket_bytes, element_size)

    def _allocate_bucket_buffer(
        self, bucket_bytes: int, dtype: torch.dtype, element_size: int
    ) -> HybridOffloadBuffer:
        capacity_numel = bucket_bytes // element_size
        buffer_id = self.next_bucket_buffer_id
        self.next_bucket_buffer_id += 1
        bucket_buffer = HybridOffloadBuffer(
            buffer=torch.empty(
                capacity_numel,
                dtype=dtype,
                device="cpu",
                pin_memory=True,
            ),
            bucket_bytes=bucket_bytes,
            dtype=dtype,
            buffer_id=buffer_id,
        )
        self.bucket_buffers_by_id[buffer_id] = bucket_buffer
        self.bucket_pinned_cpu_tensor_allocations += 1
        self.bucket_pinned_cpu_bytes_allocated += bucket_bytes
        return bucket_buffer

    def _acquire_bucket_buffer(self, src_tensor) -> HybridOffloadBuffer:
        required_bytes = src_tensor.numel() * src_tensor.element_size()
        bucket_bytes = self._select_bucket_bytes(
            required_bytes, src_tensor.element_size()
        )
        bucket_key = (src_tensor.dtype, bucket_bytes)
        free_buffers = self.bucket_free_lists[bucket_key]
        if free_buffers:
            bucket_buffer = free_buffers.pop()
            self.bucket_hits += 1
            self.step_bucket_hits += 1
        else:
            bucket_buffer = self._allocate_bucket_buffer(
                bucket_bytes,
                src_tensor.dtype,
                src_tensor.element_size(),
            )
            self.bucket_allocations += 1
            self.step_bucket_allocations += 1

        assert (
            bucket_buffer.buffer_id not in self.bucket_inflight_buffer_ids
        ), "Bucket buffer is already inflight"
        self.bucket_inflight_buffer_ids.add(bucket_buffer.buffer_id)
        return bucket_buffer

    @staticmethod
    def _buffer_view(
        bucket_buffer: HybridOffloadBuffer, shape: torch.Size, numel: int
    ) -> torch.Tensor:
        return bucket_buffer.buffer.narrow(0, 0, numel).view(shape)

    def _release_step_bucket_buffers(self):
        # Buffers stay inflight for the whole step so asynchronous H2D reloads
        # cannot race with a later offload reusing the same pinned storage.
        for buffer_id in list(self.bucket_inflight_buffer_ids):
            bucket_buffer = self.bucket_buffers_by_id.get(buffer_id)
            if bucket_buffer is None:
                continue
            self.bucket_free_lists[(bucket_buffer.dtype, bucket_buffer.bucket_bytes)].append(
                bucket_buffer
            )
        self.bucket_inflight_buffer_ids.clear()

    def offload(
        self,
        src_tensor,
        pin_memory: bool = True,
    ):
        if not isinstance(src_tensor, torch.Tensor):
            return src_tensor

        fallback_reason = None
        if self.offload_bucket_bytes is None:
            fallback_reason = "pool_disabled"
        elif not pin_memory:
            fallback_reason = "pin_memory_disabled"
        elif src_tensor.numel() == 0:
            fallback_reason = "empty_tensor"
        elif not self._should_use_bucket_buffer(src_tensor, pin_memory):
            fallback_reason = "non_strided"

        if fallback_reason is not None:
            self._record_bucket_fallback(fallback_reason)
            cpu_backup = self._make_cpu_backup(src_tensor, pin_memory=pin_memory)
            return HybridOffloadTensorState(
                device=src_tensor.device,
                shape=src_tensor.size(),
                dtype=src_tensor.dtype,
                layout=src_tensor.layout,
                numel=src_tensor.numel(),
                cpu_backup=cpu_backup,
            )

        bucket_buffer = self._acquire_bucket_buffer(src_tensor)
        cpu_backup = self._buffer_view(
            bucket_buffer, src_tensor.size(), src_tensor.numel()
        )
        cpu_backup.copy_(src_tensor, non_blocking=pin_memory)
        return HybridOffloadTensorState(
            device=src_tensor.device,
            shape=src_tensor.size(),
            dtype=src_tensor.dtype,
            layout=src_tensor.layout,
            numel=src_tensor.numel(),
            buffer_id=bucket_buffer.buffer_id,
            bucket_bytes=bucket_buffer.bucket_bytes,
        )

    def _resolve_cpu_backup(self, state: HybridOffloadTensorState) -> torch.Tensor:
        if state.cpu_backup is not None:
            return state.cpu_backup

        if state.buffer_id is None:
            self._record_bucket_fallback("missing_buffer_state")
            raise AssertionError("Offload state has no CPU backing storage")

        bucket_buffer = self.bucket_buffers_by_id.get(state.buffer_id)
        if bucket_buffer is None:
            self._record_bucket_fallback("missing_buffer_state")
            raise AssertionError("Pinned offload bucket buffer not found during reload")
        return self._buffer_view(bucket_buffer, state.shape, state.numel)

    def reload(self, state, non_blocking=None, reload_buffer=None):
        assert isinstance(state, HybridOffloadTensorState)
        device = state.device
        cpu_backup = self._resolve_cpu_backup(state)

        if non_blocking is None:
            non_blocking = state.is_pinned()

        if reload_buffer is None:
            return cpu_backup.to(device, non_blocking=non_blocking)

        assert (
            cpu_backup.size() == reload_buffer.size()
        ), "Can't copy two buffers of different sizes!"

        reload_buffer.copy_(cpu_backup, non_blocking=non_blocking)

        return reload_buffer

    def version_wrapper_offload(self, version_wrapper: _VersionWrapper):
        if not isinstance(version_wrapper.val, torch.Tensor):
            return
        # CPU outputs do not need GPU offload; keeping them inline avoids
        # bumping the version counter via host-side copy_().
        if version_wrapper.val.device.type == "cpu":
            return
        version_wrapper.val = self.offload(version_wrapper.val)

    def version_wrapper_reload(self, version_wrapper: _VersionWrapper):
        if not isinstance(version_wrapper.val, HybridOffloadTensorState):
            return

        version_wrapper.val = self.reload(version_wrapper.val)

    @staticmethod
    def tensor_ref_append(tensor_ref, version_wrapper: _VersionWrapper):
        tensor_ref.append(version_wrapper.val)

    def bulk_offload_layer(self, layer_to_offload: int):
        storage = self.storages[layer_to_offload]
        offload_info = self.offload_infos[layer_to_offload]

        with torch.musa.stream(self.d2h_stream):
            for entry in offload_info:
                saved_output = storage[entry.func][entry.storage_index]
                version_wrappers, _ = tree_flatten(saved_output)
                for version_wrapper in version_wrappers:
                    if not isinstance(version_wrapper, _VersionWrapper):
                        continue
                    if not isinstance(version_wrapper.val, torch.Tensor):
                        continue
                    self.version_wrapper_offload(version_wrapper)

    def bulk_reload_layer(self, layer_to_reload: int):
        storage = self.storages[layer_to_reload]
        # offload_info = self.offload_infos[layer_to_reload]

        with torch.musa.stream(self.h2d_stream):
            for _, items in storage.items():
                tree_map(
                    self.version_wrapper_reload,
                    items,
                )
                # for index in indexes:
                #     tree_map(
                #         HybridOffloadHandler.version_wrapper_reload,
                #         storage[func][index],
                #     )

    def layer_recompute_pre_forward_hook(self, layer_index: int):
        if layer_index <= 0:
            return

        # This hook runs when the checkpoint recompute context is entered. At
        # that point, the current layer's FSDP pre-backward unshard/copy-out has
        # already been enqueued on the main stream. Start reloading the previous
        # layer only after that copy-out, then overlap the H2D copies with the
        # current layer's recompute and backward kernels.
        self.h2d_stream.wait_stream(self.main_stream)
        self.bulk_reload_layer(layer_index - 1)

    def layer_pre_forward_hook(self):
        if self.current_layer > 0:
            # ensure previous layer kernel are finished
            self.d2h_stream.wait_stream(self.main_stream)
            # logger.debug(
            #     f"\033[92mstart to offload previous layer:{self.current_layer - 1} activations ...\033[0m"
            # )
            self.bulk_offload_layer(self.current_layer - 1)

    def layer_post_forward_hook(self):
        if self.current_layer > 0:
            # logger.debug(f"\033[92mstart to release previous layer:{self.current_layer - 1} activations ...\033[0m")
            self.main_stream.wait_stream(self.d2h_stream)
            # release previous layer reference tensor
            self.tensor_refs[self.current_layer - 1].clear()

        self.current_layer += 1

    def layer_pre_backward_hook(self):
        self.current_layer -= 1
        # assert self.current_layer >= 0

        # The previous layer was prefetched while the next layer was being
        # recomputed. Make its activation visible on the main stream before the
        # current layer's FSDP pre-backward/recompute path consumes it.
        self.main_stream.wait_stream(self.h2d_stream)

    def layer_post_backward_hook(self):
        if 0 <= self.current_layer < len(self.tensor_refs):
            # Clear refs for the layer that just finished backward. This mainly
            # helps the last layer release lingering GPU refs earlier.
            # TODO(mingyuan.wang): Verify with a memory profiler that this reduces device memory.
            self.tensor_refs[self.current_layer].clear()

        if self.current_layer == 0:
            # The step is done. Wait for outstanding H2D work to finish before
            # recycling borrowed pinned buffers back into the per-bucket free
            # lists, otherwise the next step could reuse and overwrite a host
            # buffer that is still being read by an in-flight H2D copy.
            #
            # NOTE: `torch.musa.synchronize()` is intentionally conservative.
            # If profiling shows this is too heavy, `self.h2d_stream.synchronize()`
            # should be a lighter alternative because all H2D reloads are issued
            # on `self.h2d_stream`.
            self.main_stream.wait_stream(self.h2d_stream)
            torch.musa.synchronize()
            self._release_step_bucket_buffers()
            self.completed_steps += 1
            self._maybe_print_bucket_stats()
            _dump_hybrid_dispatch_diagnostics()
            self.reset()
            self._reset_step_bucket_stats()
            # for index, storage in enumerate(self.storages):
            #     for func, items in storage.items():
            #         logger.info(f"=======index:{index} =====func:{func} ========len:{len(items)}")

            # import debugpy; debugpy.breakpoint()
            # print(f"============================")


def get_hybrid_offload_handler(
    num_layers: int = -1,
    offload_bucket_bytes: Optional[Union[int, Sequence[int]]] = None,
    offload_dynamic_bucket_granularity_bytes: Optional[int] = None,
    offload_bucket_log_interval: Optional[int] = None,
    offload_slot_bytes: Optional[int] = None,
    offload_slot_grow_factor: Optional[float] = None,
    offload_slot_log_interval: Optional[int] = None,
):
    global HYBRID_OFFLOAD_HANDLER
    if num_layers <= 0:
        assert HYBRID_OFFLOAD_HANDLER is not None

    if HYBRID_OFFLOAD_HANDLER is None:
        assert num_layers > 0
        HYBRID_OFFLOAD_HANDLER = HybridOffloadHandler(
            num_layers,
            offload_bucket_bytes=offload_bucket_bytes,
            offload_dynamic_bucket_granularity_bytes=(
                2 * 1024 * 1024
                if offload_dynamic_bucket_granularity_bytes is None
                else offload_dynamic_bucket_granularity_bytes
            ),
            offload_bucket_log_interval=offload_bucket_log_interval,
            offload_slot_bytes=offload_slot_bytes,
            offload_slot_grow_factor=offload_slot_grow_factor,
            offload_slot_log_interval=offload_slot_log_interval,
        )
    else:
        HYBRID_OFFLOAD_HANDLER.configure_bucket_pool(
            offload_bucket_bytes=offload_bucket_bytes,
            offload_dynamic_bucket_granularity_bytes=(
                offload_dynamic_bucket_granularity_bytes
            ),
            offload_bucket_log_interval=offload_bucket_log_interval,
            offload_slot_bytes=offload_slot_bytes,
            offload_slot_grow_factor=offload_slot_grow_factor,
            offload_slot_log_interval=offload_slot_log_interval,
        )

    assert HYBRID_OFFLOAD_HANDLER.num_layers > 0
    return HYBRID_OFFLOAD_HANDLER


def get_default_offload_bucket_settings():
    offload_bucket_bytes = [8 << 20, 16 << 20]
    offload_bucket_bytes.extend([(64 * i) << 20 for i in range(1, 17)])

    offload_bucket_log_interval = 2 << 20

    return offload_bucket_bytes, offload_bucket_log_interval

def set_hybrid_offload_handler(
    num_layers: int,
    offload_bucket_bytes: Optional[Union[int, Sequence[int]]] = None,
    offload_dynamic_bucket_granularity_bytes: Optional[int] = None,
    offload_bucket_log_interval: Optional[int] = None,
    offload_slot_bytes: Optional[int] = None,
    offload_slot_grow_factor: Optional[float] = None,
    offload_slot_log_interval: Optional[int] = None,
):
    global HYBRID_OFFLOAD_HANDLER
    assert num_layers > 0, "HYBRID_OFFLOAD_HANDLER num_layers <= 0"

    if HYBRID_OFFLOAD_HANDLER is not None:
        assert HYBRID_OFFLOAD_HANDLER.num_layers > 0
        HYBRID_OFFLOAD_HANDLER.configure_bucket_pool(
            offload_bucket_bytes=offload_bucket_bytes,
            offload_dynamic_bucket_granularity_bytes=(
                offload_dynamic_bucket_granularity_bytes
            ),
            offload_bucket_log_interval=offload_bucket_log_interval,
            offload_slot_bytes=offload_slot_bytes,
            offload_slot_grow_factor=offload_slot_grow_factor,
            offload_slot_log_interval=offload_slot_log_interval,
        )
        return

    HYBRID_OFFLOAD_HANDLER = HybridOffloadHandler(
        num_layers,
        offload_bucket_bytes=offload_bucket_bytes,
        offload_dynamic_bucket_granularity_bytes=(
            2 * 1024 * 1024
            if offload_dynamic_bucket_granularity_bytes is None
            else offload_dynamic_bucket_granularity_bytes
        ),
        offload_bucket_log_interval=offload_bucket_log_interval,
        offload_slot_bytes=offload_slot_bytes,
        offload_slot_grow_factor=offload_slot_grow_factor,
        offload_slot_log_interval=offload_slot_log_interval,
    )


class _HybridCachingTorchDispatchMode(TorchDispatchMode):
    @classmethod
    def ignore_compile_internals(cls):
        return True

    # Used together with _HybridCachedTorchDispatchMode to implement SAC.
    def __init__(
        self, policy_fn, storage, offload_info, tensor_ref, enable_offload=True
    ):
        self.policy_fn = policy_fn

        self.storage = storage
        self.offload_info = offload_info
        self.tensor_ref = tensor_ref

        self.offload_handler = None
        self.layer_index = None
        if enable_offload:
            self.offload_handler = get_hybrid_offload_handler()
            self.layer_index = len(self.offload_handler.storages)
            self.offload_handler.storages.append(self.storage)
            self.offload_handler.offload_infos.append(self.offload_info)
            self.offload_handler.tensor_refs.append(self.tensor_ref)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in SAC_IGNORED_OPS:
            return func(*args, **kwargs)

        kwargs = {} if kwargs is None else kwargs
        # is_recompute ensure we are in conventional forward
        policy = self.policy_fn(
            SelectiveCheckpointContext(is_recompute=False), func, *args, **kwargs
        )
        if isinstance(policy, bool):
            policy = _policy_from_bool(policy)

        is_compiling = _is_compiling(func, args, kwargs)
        _record_hybrid_dispatch(
            "forward", func, args, kwargs, is_compiling
        )

        if is_compiling:
            # Overwrite each node's "recompute" tag to add in the user annotation.
            fx_traceback.current_meta["recompute"] = policy

        out = func(*args, **kwargs)

        any_ret_has_alias_info = any(
            ret.alias_info is not None for ret in func._schema.returns
        )
        # any_ret_has_alias_info = False

        if (
            policy
            in (
                HybridCheckpointPolicy.MUST_SAVE,
                HybridCheckpointPolicy.PREFER_SAVE,
                HybridCheckpointPolicy.MUST_SAVE_OFFLOAD,
            )
            or is_compiling
        ):
            # Inductor extern kernels use the out overload and may reuse its
            # destination buffer later in the compiled graph. Keep an
            # independent value for SAC so a later in-place write cannot
            # corrupt the activation cached for backward.
            saved_out = (
                _maybe_detach(out, any_ret_has_alias_info).clone()
                if func == torch.ops.aten.addmm.out
                else out
            )
            if policy is HybridCheckpointPolicy.MUST_SAVE_OFFLOAD:
                self.tensor_ref.append(saved_out)
                self.offload_info.append(
                    HybridOffloadEntry(
                        func=func,
                        storage_index=len(self.storage[func]),
                    )
                )

            self.storage[func].append(
                tree_map(
                    lambda x: _VersionWrapper(_maybe_detach(x, any_ret_has_alias_info)),
                    saved_out,
                )
            )

        return out


class _HybridCachedTorchDispatchMode(TorchDispatchMode):
    @classmethod
    def ignore_compile_internals(cls):
        return True

    # Used together with _HybridCachedTorchDispatchMode to implement SAC.
    def __init__(
        self,
        policy_fn,
        storage,
        allow_cache_entry_mutation,
        offload_handler=None,
        layer_index=None,
    ):
        self.policy_fn = policy_fn
        self.storage = storage
        self.allow_cache_entry_mutation = allow_cache_entry_mutation
        self.offload_handler = offload_handler
        self.layer_index = layer_index
        self._reload_started = False

    def __enter__(self):
        if (
            not self._reload_started
            and self.offload_handler is not None
            and self.layer_index is not None
        ):
            self.offload_handler.layer_recompute_pre_forward_hook(self.layer_index)
            self._reload_started = True
        return super().__enter__()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in SAC_IGNORED_OPS:
            return func(*args, **kwargs)

        kwargs = {} if kwargs is None else kwargs
        policy = self.policy_fn(
            SelectiveCheckpointContext(is_recompute=True), func, *args, **kwargs
        )
        if isinstance(policy, bool):
            policy = _policy_from_bool(policy)

        is_compiling = _is_compiling(func, args, kwargs)
        _record_hybrid_dispatch(
            "recompute", func, args, kwargs, is_compiling
        )

        if (
            policy
            in (
                HybridCheckpointPolicy.MUST_SAVE,
                HybridCheckpointPolicy.PREFER_SAVE,
                HybridCheckpointPolicy.MUST_SAVE_OFFLOAD,
            )
            or is_compiling
        ):
            storage = self.storage.get(func)
            if storage is None:
                raise RuntimeError(
                    f"{func} encountered during backward, but not found in storage"
                )
            if len(storage) == 0:
                raise RuntimeError(
                    "Trying to backward an extra time. You are only allowed to backward once "
                    "on any region computed under selective activation checkpoint."
                )
            # pop in order
            cached_out = tree_map(
                lambda x: x.get_val(self.allow_cache_entry_mutation), storage.pop(0)
            )
            if func == torch.ops.aten.addmm.out:
                # Inductor ignores the return value of extern addmm and reads
                # the supplied out buffer directly. Populate that buffer from
                # the cached activation while still skipping the GEMM.
                out = kwargs["out"]
                out.copy_(cached_out)
            else:
                out = cached_out
        else:
            out = func(*args, **kwargs)
        return out


def create_hybrid_checkpoint_contexts(
    policy_fn_or_list, allow_cache_entry_mutation=False, enable_offload=True
):
    """
    Helper to avoid recomputing certain ops during activation checkpointing.
    """
    # NB: If grad_mode is disabled, checkpoint would not run forward under
    #     context_fn anyway, so proceed as usual.
    if isinstance(policy_fn_or_list, list):
        for op in policy_fn_or_list:
            if not isinstance(op, torch._ops.OpOverload):
                _extra_msg = (
                    (
                        "Please update the OpOverloadPacket to a specific OpOverload."
                        "For example, if you have `torch.ops.aten.mm`, change it to `torch.ops.aten.mm.default`."
                    )
                    if isinstance(op, torch._ops.OpOverloadPacket)
                    else ""
                )
                raise ValueError(
                    f"Expected op in `op_list` to be an OpOverload but got: {op} "
                    f"of type {type(op)}. {_extra_msg}"
                )

        def policy_fn(ctx, op, *args, **kwargs):
            if op in policy_fn_or_list:
                return CheckpointPolicy.MUST_SAVE
            else:
                return CheckpointPolicy.PREFER_RECOMPUTE

    elif callable(policy_fn_or_list):
        policy_fn = policy_fn_or_list
    else:
        raise TypeError("policy_fn_or_list must be either a function or a list of ops.")

    storage = defaultdict(list)
    offload_info = []
    tensor_ref = list()
    caching_mode = _HybridCachingTorchDispatchMode(
        policy_fn,
        storage,
        offload_info,
        tensor_ref,
        enable_offload=enable_offload,
    )
    return (
        caching_mode,
        _HybridCachedTorchDispatchMode(
            policy_fn,
            storage,
            allow_cache_entry_mutation,
            offload_handler=caching_mode.offload_handler,
            layer_index=caching_mode.layer_index,
        ),
    )


def _extract_tensor_leaves_from_pytree(tree):
    leaves, treespec = tree_flatten(tree)
    tensor_leaf_indices = []
    tensor_leaves = []
    for idx, leaf in enumerate(leaves):
        if isinstance(leaf, torch.Tensor):
            tensor_leaf_indices.append(idx)
            tensor_leaves.append(leaf)
    return leaves, treespec, tensor_leaf_indices, tensor_leaves


def _rebuild_pytree_with_tensor_leaves(
    leaves, treespec, tensor_leaf_indices, replacement_tensor_leaves
):
    rebuilt_leaves = list(leaves)
    for idx, tensor_leaf in zip(tensor_leaf_indices, replacement_tensor_leaves):
        rebuilt_leaves[idx] = tensor_leaf
    return tree_unflatten(rebuilt_leaves, treespec)


def _normalize_autograd_function_outputs(outputs):
    if isinstance(outputs, torch.Tensor):
        return (outputs,)
    if isinstance(outputs, tuple):
        return outputs
    return tuple(outputs)


def _restore_tensor_leaf_grad_semantics(reference_tensor_leaves, wrapped_tensor_leaves):
    restored_leaves = []
    for reference_leaf, wrapped_leaf in zip(reference_tensor_leaves, wrapped_tensor_leaves):
        if reference_leaf.requires_grad:
            restored_leaves.append(wrapped_leaf)
        else:
            restored_leaves.append(wrapped_leaf.detach())
    return tuple(restored_leaves)


class HybridOffloadHeadModule(torch.autograd.Function):
    @staticmethod
    def forward(ctx, offload_handler: HybridOffloadHandler, *tensor_leaves):
        # offload_handler.set_offload()
        offload_handler.layer_pre_forward_hook()
        ctx.offload_handler = offload_handler
        if len(tensor_leaves) == 1:
            return tensor_leaves[0]
        return tensor_leaves

    @staticmethod
    def backward(ctx, *grad_outputs):
        offload_handler = ctx.offload_handler
        offload_handler.layer_post_backward_hook()
        return None, *grad_outputs


class HybridOffloadTailModule(torch.autograd.Function):
    @staticmethod
    def forward(ctx, offload_handler: HybridOffloadHandler, *tensor_leaves):
        offload_handler.layer_post_forward_hook()
        ctx.offload_handler = offload_handler
        if len(tensor_leaves) == 1:
            return tensor_leaves[0]
        return tensor_leaves

    @staticmethod
    def backward(ctx, *output_grads):
        offload_handler = ctx.offload_handler
        offload_handler.layer_pre_backward_hook()
        return None, *output_grads


class HybridCheckpointWrapper(ActivationWrapper):
    """
    An ``nn.Module`` that wraps another ``nn.Module`` with checkpointing.

    Note that this module is not meant to be used directly but instead,
    it is to be used through the ``checkpoint_wrapper`` function.
    """

    def __init__(
        self,
        mod: torch.nn.Module,
        checkpoint_impl: CheckpointImpl = CheckpointImpl.NO_REENTRANT,
        checkpoint_fn=None,
        enable_offload=True,
        **checkpoint_fn_kwargs,
    ):
        super().__init__(mod)
        self.checkpoint_impl = checkpoint_impl
        self.enable_offload = enable_offload
        # import debugpy; debugpy.breakpoint()
        if checkpoint_fn is None:
            # use torch.utils.checkpoint
            self.checkpoint_fn = partial(
                torch_utils_checkpoint,
                use_reentrant=(self.checkpoint_impl == CheckpointImpl.REENTRANT),
                **checkpoint_fn_kwargs,
            )
        else:
            # Construct user-specified checkpoint function.
            self.checkpoint_fn = partial(
                checkpoint_fn,
                **checkpoint_fn_kwargs,
            )

        self.hybrid_handler = (
            get_hybrid_offload_handler() if self.enable_offload else None
        )

    @torch.compiler.disable(recursive=False)
    def forward(self, *args, **kwargs):
        # Hybrid activation checkpointing/offload is a training-only optimization.
        # In eval / no-grad mode there is no backward pass to drain the per-step
        # handler state, so bypass the wrapper entirely and run the wrapped
        # module directly.
        if (not self.training) or (not torch.is_grad_enabled()):
            return self._checkpoint_wrapped_module(*args, **kwargs)

        if self.enable_offload:
            # import debugpy; debugpy.breakpoint()
            # step1: apply OffloadHeadModule
            input_tree = (args, kwargs)
            (
                input_leaves,
                input_treespec,
                input_tensor_leaf_indices,
                input_tensor_leaves,
            ) = _extract_tensor_leaves_from_pytree(input_tree)

            if len(input_tensor_leaves) > 0:
                wrapped_input_leaves = _normalize_autograd_function_outputs(
                    HybridOffloadHeadModule.apply(
                        self.hybrid_handler,
                        *input_tensor_leaves,
                    )
                )
                wrapped_input_leaves = _restore_tensor_leaf_grad_semantics(
                    input_tensor_leaves,
                    wrapped_input_leaves,
                )
                new_args, new_kwargs = _rebuild_pytree_with_tensor_leaves(
                    input_leaves,
                    input_treespec,
                    input_tensor_leaf_indices,
                    wrapped_input_leaves,
                )
            else:
                # No tensor leaf means HeadModule cannot participate in autograd.
                # Keep the original structure and fall back to direct hook semantics.
                self.hybrid_handler.layer_pre_forward_hook()
                new_args, new_kwargs = args, kwargs
        else:
            new_args, new_kwargs = args, kwargs

        # step2: apply selective checkpoint
        # Support keyword arguments for reentrant checkpoint. Note that this
        # only works if user has specified self.checkpoint_impl and is not
        # using their own custom checkpoint_fn.
        assert self.checkpoint_impl == CheckpointImpl.NO_REENTRANT

        if new_kwargs != {}:
            # Pack the args and kwargs
            flat_args, kwarg_keys = _pack_kwargs(*new_args, **new_kwargs)

            # Function that only takes (packed) args, but can unpack them
            # into the original args and kwargs for the checkpointed
            # function, and runs that function.
            def my_function(*inputs):
                # unpack back into args and kwargs
                unpacked_args, unpacked_kwargs = _unpack_kwargs(inputs, kwarg_keys)
                # run original module
                return self._checkpoint_wrapped_module(
                    *unpacked_args, **unpacked_kwargs
                )

            # Pass the function that only takes packed args into reentrant
            # checkpoint API.
            output = self.checkpoint_fn(  # type: ignore[misc]
                my_function,
                *flat_args,
            )
        else:
            output = self.checkpoint_fn(  # type: ignore[misc]
                self._checkpoint_wrapped_module, *new_args, **new_kwargs
            )

        if not self.enable_offload:
            return output

        # step3: apply OffloadTailModule
        (
            output_leaves,
            output_treespec,
            output_tensor_leaf_indices,
            output_tensor_leaves,
        ) = _extract_tensor_leaves_from_pytree(output)

        if len(output_tensor_leaves) == 0:
            self.hybrid_handler.layer_post_forward_hook()
            return output

        wrapped_output_leaves = _normalize_autograd_function_outputs(
            HybridOffloadTailModule.apply(
                self.hybrid_handler,
                *output_tensor_leaves,
            )
        )
        wrapped_output_leaves = _restore_tensor_leaf_grad_semantics(
            output_tensor_leaves,
            wrapped_output_leaves,
        )
        return _rebuild_pytree_with_tensor_leaves(
            output_leaves,
            output_treespec,
            output_tensor_leaf_indices,
            wrapped_output_leaves,
        )


def hybrid_checkpoint_wrapper(
    module: torch.nn.Module,
    checkpoint_impl: CheckpointImpl = CheckpointImpl.NO_REENTRANT,
    checkpoint_fn=None,
    enable_offload=True,
    **checkpoint_fn_kwargs,
) -> torch.nn.Module:
    """
    Wrap a module for activation checkpointing.
    """

    if checkpoint_impl == CheckpointImpl.REENTRANT:
        warnings.warn(
            f"Please specify {CheckpointImpl.NO_REENTRANT} as "
            f"{CheckpointImpl.REENTRANT} will soon be removed as "
            "the default and eventually deprecated.",
            FutureWarning,
            stacklevel=2,
        )
    return HybridCheckpointWrapper(
        module,
        checkpoint_impl,
        checkpoint_fn,
        enable_offload=enable_offload,
        **checkpoint_fn_kwargs,
    )


# selective activation checkpoint operator list
_save_list = {
    # torch.ops.aten.mm.default,
    # torch.ops.aten.addmm.default,  # WanAttentionBlock use linear with bias
    # torch.ops.aten.addmm.out,  # compiled linear with bias
    torch.ops.aten._scaled_dot_product_attention_flash_musa.default,
}

# selective activation offload operator list
_cpu_save_list = {
    # torch.ops.aten.mm.default,
    # torch.ops.aten.addmm.default,  # WanAttentionBlock use linear with bias
    # torch.ops.aten.addmm.out,  # compiled linear with bias

    # NOTE: SDPA output is non contiguous, and the contiguous kernel may have
    # contention with other compute kernels, so we use SAC for SDPA.
    torch.ops.aten._scaled_dot_product_attention_flash_musa.default,
}


def _apply_hybrid_sac_to_transformer_block(module: nn.Module, noop=False):

    enable_offload = bool(_cpu_save_list)

    def _get_custom_policy():
        def _custom_policy(ctx, func, *args, **kwargs):
            to_save = func in _save_list

            if to_save:
                if func in _cpu_save_list:
                    return HybridCheckpointPolicy.MUST_SAVE_OFFLOAD
                else:
                    return HybridCheckpointPolicy.MUST_SAVE
            else:
                return HybridCheckpointPolicy.PREFER_RECOMPUTE

        return _custom_policy

    def selective_checkpointing_context_fn():
        return create_hybrid_checkpoint_contexts(
            _get_custom_policy(), enable_offload=enable_offload
        )

    if noop:
        return hybrid_checkpoint_wrapper(
                module,
                context_fn=noop_context_fn,
                preserve_rng_state=True,
                enable_offload=enable_offload,
            )
    else:
        return hybrid_checkpoint_wrapper(
            module,
            context_fn=selective_checkpointing_context_fn,
            preserve_rng_state=True,
            enable_offload=enable_offload,
        )
