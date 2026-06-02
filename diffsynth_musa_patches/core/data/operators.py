from PIL import Image, UnidentifiedImageError
import diffsynth
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")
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
    """Add better error handling to LoadImage operator."""
    diffsynth.core.data.operators.LoadImage.__call__ = call_patched
    
apply_operators()