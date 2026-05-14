import contextlib
from contextlib import contextmanager


_patched = False


def patch_accelerator_no_sync():
    """Patch Accelerator.no_sync to use set_requires_all_reduce instead of set_requires_gradient_sync."""
    global _patched
    if _patched:
        return
    _patched = True

    from accelerate import Accelerator
    from accelerate.utils.dataclasses import DistributedType

    @contextmanager
    def patched_no_sync(self, model):
        if self.is_fsdp2:
            model.set_requires_all_reduce(False)
            try:
                yield
            finally:
                model.set_requires_all_reduce(True)
        else:
            context = contextlib.nullcontext
            if self.use_distributed:
                if self.distributed_type != DistributedType.DEEPSPEED or self.state.deepspeed_plugin.zero_stage < 2:
                    context = getattr(model, "no_sync", context)

            with context():
                yield

    Accelerator.no_sync = patched_no_sync
