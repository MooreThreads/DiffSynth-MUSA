from contextlib import contextmanager


_patched = False


def patch_accelerator_no_sync():
    """Use the HSDP-specific all-reduce control for FSDP2 accumulation."""
    global _patched
    if _patched:
        return
    _patched = True

    from accelerate import Accelerator
    original_no_sync = Accelerator.no_sync

    @contextmanager
    def patched_no_sync(self, model):
        if self.is_fsdp2:
            model.set_requires_all_reduce(False)
            try:
                yield
            finally:
                model.set_requires_all_reduce(True)
        else:
            with original_no_sync(self, model):
                yield

    Accelerator.no_sync = patched_no_sync
