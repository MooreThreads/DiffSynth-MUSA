import random
import torch
import diffsynth

MAX_RETRY = 10


def _move_to_device(data, device):
    """Recursively move all tensors in a nested structure to device."""
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=True)
    elif isinstance(data, dict):
        return {k: _move_to_device(v, device) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        moved = [_move_to_device(v, device) for v in data]
        return type(data)(moved)
    return data


def getitem_patched(self, data_id):
    current_idx = data_id
    data_len = len(self.cached_data) if self.load_from_cache else len(self.data)

    for attempt in range(MAX_RETRY + 1):
        try:
            if self.load_from_cache:
                data = self.cached_data[current_idx % len(self.cached_data)]
                # If cache_map_location is set (e.g. GPU), load .pth directly to that device
                map_loc = getattr(self, 'cache_map_location', 'cpu')
                data = torch.load(data, map_location=map_loc, weights_only=False)
            else:
                data = self.data[current_idx % len(self.data)].copy()
                for key in self.data_file_keys:
                    if key in data:
                        if key in self.special_operator_map:
                            data[key] = self.special_operator_map[key](data[key])
                        elif key in self.data_file_keys:
                            data[key] = self.main_data_operator(data[key])
            return data

        except Exception as e:
            print(f"[DataLoader] Error loading index {current_idx} (attempt {attempt + 1}/{MAX_RETRY + 1}): {e}")
            if attempt < MAX_RETRY:
                current_idx = random.randint(0, data_len - 1)
            else:
                raise RuntimeError(f"[DataLoader] Failed to load data after {MAX_RETRY + 1} attempts. Last error: {e}") from e


def apply_unified_dataset():
    """Patch UnifiedDataset.__getitem__ to handle errors gracefully and support GPU cache loading."""
    diffsynth.core.data.unified_dataset.UnifiedDataset.__getitem__ = getitem_patched

apply_unified_dataset()
