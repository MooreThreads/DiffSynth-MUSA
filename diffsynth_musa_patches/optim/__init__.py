import warnings

import torch


def _load_musa_fused_adamw():
    """Load FusedAdamW across torch_musa package layouts."""

    try:
        from torch_musa.optim import FusedAdamW
    except (ImportError, AttributeError):
        try:
            from torch_musa.optim.fused_adamw import FusedAdamW
        except (ImportError, AttributeError):
            return None
    return FusedAdamW


def create_adamw(
    params,
    *,
    lr,
    weight_decay,
    use_musa_fused=False,
    use_torch_fused=False,
    foreach=False,
):
    """Create the fastest available AdamW without mixing incompatible kwargs.

    torch_musa.optim.FusedAdamW is already a multi-tensor fused optimizer and
    does not accept PyTorch AdamW's ``foreach`` or ``fused`` keyword arguments.
    ``foreach`` therefore applies only to the torch.optim.AdamW fallback.
    """

    if use_musa_fused:
        fused_adamw = _load_musa_fused_adamw()
        if fused_adamw is not None:
            return fused_adamw(
                params,
                lr=lr,
                weight_decay=weight_decay,
            )
        warnings.warn(
            "torch_musa.optim.FusedAdamW is unavailable; falling back to "
            "torch.optim.AdamW(foreach=False).",
            RuntimeWarning,
            stacklevel=2,
        )

    adamw_kwargs = {"foreach": foreach}
    if use_torch_fused:
        adamw_kwargs["fused"] = True
    return torch.optim.AdamW(
        params,
        lr=lr,
        weight_decay=weight_decay,
        **adamw_kwargs,
    )
