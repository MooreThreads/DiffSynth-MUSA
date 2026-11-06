import contextvars

import torch
import diffsynth
from diffsynth.pipelines.wan_video import (
    model_fn_wan_video as _upstream_model_fn_wan_video,
)


# Upstream owns the model function. This context-local state only adjusts its
# checkpoint helper for the RLinf training-only ``recompute_num_layers`` option.
_recompute_state = contextvars.ContextVar("wan_recompute_state", default=None)
_upstream_gradient_checkpoint_forward = diffsynth.pipelines.wan_video.gradient_checkpoint_forward


def _gradient_checkpoint_forward_with_limit(block, use_checkpointing, use_offload, *inputs):
    state = _recompute_state.get()
    if state is None:
        return _upstream_gradient_checkpoint_forward(
            block, use_checkpointing, use_offload, *inputs
        )
    layer_id, layer_limit = state
    _recompute_state.set((layer_id + 1, layer_limit))
    enabled = layer_id < layer_limit
    return _upstream_gradient_checkpoint_forward(
        block, enabled and use_checkpointing, enabled and use_offload, *inputs
    )


def _call_upstream_model_fn(args, kwargs):
    recompute_num_layers = kwargs.pop("recompute_num_layers", None)
    token = _recompute_state.set((0, max(0, recompute_num_layers))) if recompute_num_layers is not None else None
    try:
        if token is not None:
            diffsynth.pipelines.wan_video.gradient_checkpoint_forward = _gradient_checkpoint_forward_with_limit
        return _upstream_model_fn_wan_video(*args, **kwargs)
    finally:
        if token is not None:
            diffsynth.pipelines.wan_video.gradient_checkpoint_forward = _upstream_gradient_checkpoint_forward
            _recompute_state.reset(token)
def model_fn_wan_video_patched(*args, **kwargs):
    """Apply MUSA input dtype compatibility before delegating upstream.

    Keeping the implementation in ``diffsynth`` means new WanVideo features
    (for example WanToDance) are inherited automatically instead of requiring
    another copied model function here.
    """
    # The first positional argument is ``dit``; all pipeline callers currently
    # use keywords, but support both forms without changing the upstream API.
    dit = kwargs.get("dit", args[0] if args else None)
    if dit is not None:
        model_dtype = next(dit.parameters()).dtype
        for name in ("latents", "y", "context"):
            value = kwargs.get(name)
            if value is not None and value.dtype != model_dtype:
                kwargs[name] = value.to(dtype=model_dtype)
        timestep = kwargs.get("timestep")
        if timestep is not None:
            time_dtype = next(dit.time_embedding.parameters()).dtype
            if timestep.dtype != time_dtype:
                kwargs["timestep"] = timestep.to(dtype=time_dtype)

    # ``recompute_num_layers`` is consumed by the compatibility dispatcher;
    # all other (including future WanToDance) arguments remain upstream-owned.
    return _call_upstream_model_fn(args, kwargs)


def apply_wan_video():
    diffsynth.pipelines.wan_video.model_fn_wan_video = model_fn_wan_video_patched
    
apply_wan_video()