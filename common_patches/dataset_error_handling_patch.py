"""
Dataset Error Handling Patch - Robust error handling for UnifiedDataset.

When loading data fails (e.g., corrupted image, unsupported format),
it randomly selects another sample instead of crashing the training.
"""

import random


def _patch_unified_dataset():
    """Patch UnifiedDataset.__getitem__ to handle errors gracefully."""
    from diffsynth.core.data.unified_dataset import UnifiedDataset

    original_getitem = UnifiedDataset.__getitem__

    def patched_getitem(self, data_id):
        current_idx = data_id

        while True:
            try:
                if self.load_from_cache:
                    data = self.cached_data[current_idx % len(self.cached_data)]
                    data = self.cached_data_operator(data)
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
                import os
                if os.getenv("DEBUG_DATALOADER", "0") == "1":
                    print(f"[DataLoader] Error at index {current_idx}: {e}")
                current_idx = random.randint(
                    0,
                    len(self.cached_data) - 1 if self.load_from_cache else len(self.data) - 1
                )

    UnifiedDataset.__getitem__ = patched_getitem


def _patch_operators():
    """Add better error handling to LoadImage operator."""
    from diffsynth.core.data.operators import LoadImage
    from PIL import Image, UnidentifiedImageError

    original_call = LoadImage.__call__

    def patched_call(self, data: str):
        try:
            image = Image.open(data)
            if self.convert_RGB:
                image = image.convert("RGB")
            if self.convert_RGBA:
                image = image.convert("RGBA")
            return image
        except UnidentifiedImageError as e:
            raise ValueError(f"Cannot identify image file: {data}") from e
        except Exception as e:
            raise ValueError(f"Failed to load image {data}: {e}") from e

    LoadImage.__call__ = patched_call


# Apply patches
try:
    _patch_unified_dataset()
    _patch_operators()
    print("[ErrorPatch] Applied dataset error handling patches")
except Exception as e:
    print(f"[ErrorPatch] Warning: {e}")
