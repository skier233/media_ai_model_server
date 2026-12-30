import io

import pytest
import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import pil_to_tensor

from lib.model.preprocessing_python.image_preprocessing import _load_image_tensor
from lib.model.preprocessing_python.image_source import inspect_image


def encode(image, fmt, **options):
    buffer = io.BytesIO()
    image.save(buffer, fmt, **options)
    return buffer.getvalue()


def sample():
    pixels = torch.arange(6 * 4 * 3, dtype=torch.uint8).reshape(4, 6, 3).numpy() * 3
    return Image.fromarray(pixels)


@pytest.mark.parametrize("fmt,options", [("PNG", {}), ("WEBP", {"lossless": True})])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_orientation_matches_pillow(fmt, options, orientation):
    exif = Image.Exif()
    exif[0x0112] = orientation
    data = encode(sample(), fmt, exif=exif, **options)

    source = inspect_image("a", data, 1000)
    expected = pil_to_tensor(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))

    assert source.orientation == orientation
    assert torch.equal(_load_image_tensor(source), expected)


def test_jpeg_orientation_is_applied():
    exif = Image.Exif()
    exif[0x0112] = 6
    source = inspect_image("a", encode(sample(), "JPEG", exif=exif), 1000)
    assert tuple(_load_image_tensor(source).shape) == (3, 6, 4)


def test_broken_exif_is_ignored():
    source = inspect_image("a", encode(sample(), "JPEG", exif=b"Exif\0\0broken"), 1000)
    assert source.orientation == 1


def test_text_forms_do_not_contain_image_data():
    data = encode(sample(), "PNG")
    source = inspect_image("my-id", data, 1000)
    assert str(source) == "my-id"
    assert repr(data) not in repr(source) and "PNG" not in repr(source)


def test_rejects_unusable_images():
    frames = [Image.new("RGB", (4, 4), color) for color in ("red", "blue")]
    animated = encode(frames[0], "WEBP", save_all=True, append_images=frames[1:])
    for data, message in [
        (b"", "Unsupported or corrupt"),
        (b"not an image", "Unsupported or corrupt"),
        (encode(sample(), "GIF"), "Unsupported or corrupt"),
        (animated, "Animated WebP"),
        (encode(Image.new("RGB", (100, 11)), "PNG"), "megapixels"),
        (encode(Image.new("1", (20000, 20000)), "PNG"), "too large"),
    ]:
        with pytest.raises(ValueError, match=message):
            inspect_image("a", data, 1000)


def test_released_source_cannot_be_decoded():
    source = inspect_image("a", encode(sample(), "PNG"), 1000)
    source.release()
    with pytest.raises(ValueError, match="released"):
        _load_image_tensor(source)
