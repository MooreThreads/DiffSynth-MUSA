"""Deterministic backward for repeated ``index_select(dim=0)``.

MUSA's native backward accumulates rows with an atomic scatter.  The order of
those atomics is not fixed when an index occurs more than once, which makes
AdaLN modulation gradients vary between otherwise identical runs.  This
implementation keeps the native gather and computes backward as the narrow
matrix product ``one_hot(indices).T @ grad_output``. H3 has very few source
rows, so this avoids both atomic accumulation and a token-by-hidden sort.

The op intentionally supports the 2-D ``(rows, hidden)`` tensors used by H3;
callers can reshape higher-rank inputs to that form at the boundary.
"""

from __future__ import annotations

import threading
import weakref

import torch


_ASSIGNMENT_CACHE = {}
_ASSIGNMENT_CACHE_LOCK = threading.Lock()


def _remove_cached_assignment(key, index_ref):
    with _ASSIGNMENT_CACHE_LOCK:
        entry = _ASSIGNMENT_CACHE.get(key)
        if entry is not None and entry[0] is index_ref:
            _ASSIGNMENT_CACHE.pop(key, None)


def _cached_assignment(
    grad_output: torch.Tensor, indices: torch.Tensor, source_rows: int
) -> torch.Tensor:
    """Build one assignment per live indices tensor and reuse it across blocks."""
    if grad_output.device != indices.device:
        raise ValueError(
            "grad_output and indices must share a device, got "
            f"{grad_output.device} and {indices.device}"
        )
    key = (
        id(indices),
        indices._version,
        source_rows,
        grad_output.dtype,
        grad_output.device,
    )
    with _ASSIGNMENT_CACHE_LOCK:
        entry = _ASSIGNMENT_CACHE.get(key)
        if entry is not None and entry[0]() is indices:
            return entry[1]

        assignment = torch.nn.functional.one_hot(
            indices, num_classes=source_rows
        ).transpose(0, 1).contiguous().to(dtype=grad_output.dtype)
        index_ref = weakref.ref(
            indices,
            lambda ref, cache_key=key: _remove_cached_assignment(cache_key, ref),
        )
        _ASSIGNMENT_CACHE[key] = (index_ref, assignment)
        return assignment


def clear_deterministic_index_select_cache() -> None:
    """Release cached assignments, primarily for validation and teardown."""
    with _ASSIGNMENT_CACHE_LOCK:
        _ASSIGNMENT_CACHE.clear()


@torch.library.custom_op(
    "diffsynth_musa::deterministic_index_select_backward", mutates_args=()
)
def _deterministic_index_select_backward_op(
    grad_output: torch.Tensor, indices: torch.Tensor, source_rows: int
) -> torch.Tensor:
    """Opaque fixed-GEMM backward that Inductor must not rewrite."""
    if grad_output.ndim != 2:
        raise ValueError("grad_output must be 2-D (selected_rows, hidden)")
    assignment = _cached_assignment(grad_output, indices, source_rows)
    return torch.matmul(assignment, grad_output)


@_deterministic_index_select_backward_op.register_fake
def _deterministic_index_select_backward_fake(
    grad_output: torch.Tensor, indices: torch.Tensor, source_rows: int
) -> torch.Tensor:
    return grad_output.new_empty((source_rows, grad_output.shape[1]))


@torch.library.custom_op(
    "diffsynth_musa::deterministic_index_select", mutates_args=()
)
def _deterministic_index_select_op(
    source: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Opaque gather forward used inside compiled H3 modulation graphs."""
    return torch.index_select(source, 0, indices)


@_deterministic_index_select_op.register_fake
def _deterministic_index_select_fake(
    source: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    return source.new_empty((indices.shape[0], source.shape[1]))


def _setup_deterministic_index_select_context(ctx, inputs, output):
    source, indices = inputs
    ctx.save_for_backward(indices)
    ctx.source_rows = source.shape[0]


def _deterministic_index_select_autograd(ctx, grad_output):
    (indices,) = ctx.saved_tensors
    grad_source = _deterministic_index_select_backward_op(
        grad_output.contiguous(), indices, ctx.source_rows
    )
    return grad_source, None


_deterministic_index_select_op.register_autograd(
    _deterministic_index_select_autograd,
    setup_context=_setup_deterministic_index_select_context,
)


def deterministic_index_select(
    source: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Drop-in 2-D replacement for ``source.index_select(0, indices)``."""
    if source.ndim != 2 or indices.ndim != 1:
        raise ValueError("source must be 2-D and indices must be 1-D")
    if source.device != indices.device:
        raise ValueError(
            f"source and indices must share a device, got {source.device} and "
            f"{indices.device}"
        )
    if indices.dtype != torch.long:
        indices = indices.to(dtype=torch.long)
    return _deterministic_index_select_op(source, indices)


__all__ = [
    "clear_deterministic_index_select_cache",
    "deterministic_index_select",
]
