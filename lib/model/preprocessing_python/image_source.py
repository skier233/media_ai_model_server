"""In-memory image input for the image pipelines.

An ``ImageSource`` takes the place of a filesystem path as the pipeline's
``image_path`` input. Its string form is the caller's ID, so logs and
``asset_id`` fields never contain image bytes.
"""

import io
from dataclasses import dataclass, field
from typing import Optional

from PIL import Image

SUPPORTED_FORMATS = ("JPEG", "PNG", "WEBP")
_EXIF_ORIENTATION_TAG = 0x0112


@dataclass(eq=False)
class ImageSource:
    asset_id: str
    data: Optional[bytes] = field(repr=False)
    orientation: int = 1

    def __str__(self) -> str:
        return self.asset_id

    def release(self) -> None:
        self.data = None


def inspect_image(asset_id: str, data: bytes, max_pixels: int) -> ImageSource:
    """Check format and dimensions from the header, without decoding pixels.

    Raises ``ValueError`` with a client-safe message if the image is unusable.
    """
    try:
        image = Image.open(io.BytesIO(data), formats=SUPPORTED_FORMATS)
    except Image.DecompressionBombError as exc:
        raise ValueError("Image dimensions are too large") from exc
    except Exception as exc:
        raise ValueError("Unsupported or corrupt image. Supported formats: JPEG, PNG, WebP") from exc

    with image:
        width, height = image.size
        if width * height > max_pixels:
            raise ValueError(
                f"Image dimensions {width}x{height} exceed the limit of {max_pixels / 1_000_000:g} megapixels"
            )
        if image.format == "WEBP" and getattr(image, "is_animated", False):
            raise ValueError("Animated WebP images are not supported")
        # Do not use image.getexif(): for PNG it can decode the whole image.
        orientation = _read_orientation(image.info.get("exif"))

    return ImageSource(asset_id=asset_id, data=data, orientation=orientation)


def _read_orientation(exif_bytes) -> int:
    if not exif_bytes:
        return 1
    try:
        exif = Image.Exif()
        exif.load(exif_bytes)
        orientation = int(exif.get(_EXIF_ORIENTATION_TAG, 1))
    except Exception:
        return 1  # Broken metadata must not reject a readable image.
    return orientation if 1 <= orientation <= 8 else 1


def apply_orientation(tensor, orientation: int):
    """Rotate/flip a CHW tensor so it is upright for its EXIF orientation."""
    if orientation >= 5:
        tensor = tensor.transpose(-2, -1)
    flip_dims = {
        2: (-1,), 3: (-2, -1), 4: (-2,),
        6: (-1,), 7: (-2, -1), 8: (-2,),
    }.get(orientation)
    return tensor.flip(flip_dims) if flip_dims else tensor
