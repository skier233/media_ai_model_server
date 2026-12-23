"""The decode-time downscale keeps enough pixels for every spec on both axes."""
import pytest

from lib.pipeline.preprocess_spec import PreprocessSpec, decode_long_edge_for_specs, vr_view_size

TAGGING = PreprocessSpec(width=512, height=512, normalization=1)
CLIP_518 = PreprocessSpec(width=518, height=518, normalization=0, center_crop=True, interpolation="bicubic")
DETECTOR = PreprocessSpec(max_long_edge=640)
REGION_SOURCE = PreprocessSpec(max_long_edge=1920)
NATIVE = PreprocessSpec()


def _decoded_size(width, height, long_edge):
    """What the decode backends produce for a cap (mp_decode's rounding)."""
    if long_edge <= 0 or max(width, height) <= long_edge:
        return width, height
    scale = long_edge / max(width, height)
    return max(2, round(width * scale)), max(2, round(height * scale))


@pytest.mark.parametrize("width,height", [(3840, 2160), (1920, 1080), (1280, 720), (1080, 1920), (1440, 1080)])
def test_a_squashed_spec_is_never_upscaled(width, height):
    edge = decode_long_edge_for_specs([TAGGING], width, height)
    decoded_width, decoded_height = _decoded_size(width, height, edge)
    assert decoded_width >= 512 and decoded_height >= 512
    # ... and the frame is still downscaled as far as that allows.
    assert min(decoded_width, decoded_height) == 512


def test_a_center_cropped_spec_keeps_its_short_edge():
    edge = decode_long_edge_for_specs([CLIP_518], 3840, 2160)
    assert min(_decoded_size(3840, 2160, edge)) == 518


def test_the_largest_requirement_wins():
    assert decode_long_edge_for_specs([TAGGING, DETECTOR], 3840, 2160) == 911   # 512 rows of 16:9
    assert decode_long_edge_for_specs([TAGGING, DETECTOR, REGION_SOURCE], 3840, 2160) == 1920


@pytest.mark.parametrize("specs,width,height", [
    ([TAGGING, NATIVE], 3840, 2160),        # a native spec needs the full frame
    ([TAGGING], 640, 360),                   # source already smaller than the spec
    ([REGION_SOURCE], 1920, 1080),           # cap equals the source
    ([], 3840, 2160),
    ([TAGGING], 0, 0),
])
def test_no_cap_when_the_source_cannot_be_reduced(specs, width, height):
    assert decode_long_edge_for_specs(specs, width, height) == 0


@pytest.mark.parametrize("width,height", [(5760, 2880), (3840, 3840)])
def test_a_vr_frame_is_sized_against_the_view_that_is_kept(width, height):
    edge = decode_long_edge_for_specs([TAGGING], width, height, vr_video=True)
    view_width, view_height = vr_view_size(*_decoded_size(width, height, edge))
    assert view_width >= 512 and view_height >= 512
