import warnings

import diffsynth
from PIL import Image, ImageFile, UnidentifiedImageError

warnings.filterwarnings("ignore", category=UserWarning, module="PIL")


def _route_by_extension_patched(self, data: str):
    """Treat the dataset's mislabeled ``.bmp`` files as regular images.

    The relation-art metadata contains four files whose names end in ``.bmp``
    but whose contents are valid JPEGs.  DiffSynth routes by filename suffix
    before Pillow sees the file, so those samples otherwise fail with
    ``Unsupported file``.  Reuse the normal image operator (the entry that
    handles jpg/jpeg/png/webp) while leaving all other extension routing
    unchanged.
    """
    extension = data.rsplit(".", 1)[-1].lower()
    if extension == "bmp":
        for extensions, operator in self.operator_map:
            if extensions is not None and any(
                image_extension in extensions
                for image_extension in ("jpg", "jpeg", "png", "webp")
            ):
                return operator(data)
    return _ORIGINAL_ROUTE_BY_EXTENSION(self, data)


_ORIGINAL_ROUTE_BY_EXTENSION = diffsynth.core.data.operators.RouteByExtensionName.__call__


def call_patched(self, data: str):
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


def apply_operators():
    """Patch image loading for the relation-art dataset.

    A small number of source JPEGs are truncated by only a few bytes.  Pillow
    can still decode these images when this flag is enabled; without it every
    occurrence causes the dataset retry path to substitute a random sample.
    """
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    diffsynth.core.data.operators.LoadImage.__call__ = call_patched
    diffsynth.core.data.operators.RouteByExtensionName.__call__ = _route_by_extension_patched


apply_operators()
