"""Ulysses collectives for a [batch, sequence, heads, head_dim] layout."""

import torch
import torch.distributed as dist
import torch.nn.functional as F


_SP_GROUP = None


def set_ulysses_group(group):
    global _SP_GROUP
    _SP_GROUP = group


def get_ulysses_group():
    if _SP_GROUP is None:
        raise RuntimeError("Ulysses group is not initialized")
    return _SP_GROUP


def get_ulysses_size():
    return _SP_GROUP.size() if _SP_GROUP is not None else 1


def shard_sequence(x, dim, group):
    """Pad only the global tail. The slice backward keeps gradients local for FSDP."""
    size = group.size()
    padding = -x.size(dim) % size
    if padding:
        x = F.pad(x, (0, 0) * (x.ndim - dim - 1) + (0, padding))
    return x.chunk(size, dim=dim)[group.rank()].contiguous()


def _all_to_all_4d(x, scatter_idx, gather_idx, group):
    # Split heads and join tokens, or do the reverse after attention.
    send = x.unflatten(scatter_idx, (group.size(), -1)).movedim(scatter_idx, 0).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    return recv.movedim(0, gather_idx).flatten(gather_idx, gather_idx + 1).contiguous()


class SeqAllToAll4D(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scatter_idx, gather_idx, group):
        ctx.scatter_idx, ctx.gather_idx, ctx.group = scatter_idx, gather_idx, group
        return _all_to_all_4d(x, scatter_idx, gather_idx, group)

    @staticmethod
    def backward(ctx, grad):
        return _all_to_all_4d(grad, ctx.gather_idx, ctx.scatter_idx, ctx.group), None, None, None


class SeqAllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.rank, ctx.length = group.rank(), x.size(1)
        out = x.new_empty((group.size() * x.size(0), *x.shape[1:]))
        dist.all_gather_into_tensor(out, x.contiguous(), group=group)
        return out.unflatten(0, (group.size(), -1)).transpose(0, 1).flatten(1, 2)

    @staticmethod
    def backward(ctx, grad):
        # Each rank computes the same loss. Do not sum its derivative again.
        return grad.narrow(1, ctx.rank * ctx.length, ctx.length).contiguous(), None
