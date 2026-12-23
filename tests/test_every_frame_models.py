"""Models that need every frame are fed by the shared video preprocessor, and a
request is only given the preprocessing its models read."""
import threading
import types

import numpy as np
import pytest

from lib.async_lib.async_processing import model_skip_reason
from lib.model.dense_frames import DenseFrameStream, DenseStreamError, dense_stream_for
from lib.model.video_preprocessor import VideoPreprocessorModel
from lib.pipeline.preprocess_spec import PreprocessSpec

TAGGING = PreprocessSpec(width=512, height=512, normalization=1)
DETECTOR = PreprocessSpec(max_long_edge=640)
REGION_SOURCE = PreprocessSpec(max_long_edge=1920)


def _preprocessor(specs, consumers, dense=()):
    model = VideoPreprocessorModel.__new__(VideoPreprocessorModel)
    model.specs = list(specs)
    model.spec_consumers = consumers
    model.dense_consumers = list(dense)
    return model


# ── per-request specs ────────────────────────────────────────────────────

CONSUMERS = {
    TAGGING.key: {"tagger"},
    DETECTOR.key: {"face_detector", "face_embedder"},
    REGION_SOURCE.key: {"face_detector", "face_embedder"},
}


@pytest.mark.parametrize("requested,expected", [
    (["tagger"], [TAGGING]),
    (["face_embedder"], [REGION_SOURCE, DETECTOR]),
    (["tagger", "face_detector"], [REGION_SOURCE, DETECTOR, TAGGING]),
    (None, [REGION_SOURCE, DETECTOR, TAGGING]),          # a request that names no models
    ([], [REGION_SOURCE, DETECTOR, TAGGING]),
    (["unknown_model"], [REGION_SOURCE, DETECTOR, TAGGING]),   # never starve a model of its frames
])
def test_a_request_gets_only_the_specs_its_models_read(requested, expected):
    model = _preprocessor([REGION_SOURCE, DETECTOR, TAGGING], CONSUMERS)
    assert model._active_specs(requested) == expected


def test_an_unwired_preprocessor_produces_every_spec():
    model = _preprocessor([REGION_SOURCE, TAGGING], None)
    assert model._active_specs(["tagger"]) == [REGION_SOURCE, TAGGING]


# ── which requests decode every frame ────────────────────────────────────

def _shot_model():
    return types.SimpleNamespace(
        config_name="shots", model_file_name="shots_artifact", model_category=["shot_boundaries"],
        whole_asset_model=True, requires_every_frame=True,
    )


@pytest.mark.parametrize("skipped,requested,runs", [
    (None, ["shots"], True),
    (None, ["shots_artifact", "tagger"], True),
    (None, ["tagger"], False),                    # names other models only
    (None, None, False),                          # names no models: the usual per-frame analysis
    (["shot_boundaries"], ["shots"], False),      # its category is skipped
])
def test_every_frame_is_decoded_only_when_the_model_will_run(skipped, requested, runs):
    shots = _shot_model()
    model = _preprocessor([TAGGING], {TAGGING.key: {"tagger"}}, dense=[shots])
    assert model._dense_models_for(skipped, requested) == ([shots] if runs else [])
    # ... which is exactly when the model's own skip gate lets it run.
    assert (model_skip_reason(shots, skipped, requested) is None) is runs


# ── the stream ───────────────────────────────────────────────────────────

def _clip(count):
    return np.zeros((count, 4, 4, 3), dtype=np.uint8)


def test_a_stream_delivers_clips_then_the_segment_counts():
    stream = DenseFrameStream(4, 4)
    assert stream.put(0, _clip(3)) and stream.put(1, _clip(2))
    stream.finish([3, 2])
    assert [(segment, len(frames)) for segment, frames in stream] == [(0, 3), (1, 2)]
    assert stream.segment_counts == [3, 2]


def test_a_decode_failure_reaches_the_reader():
    stream = DenseFrameStream(4, 4)
    stream.put(0, _clip(1))
    stream.fail(RuntimeError("seek landed after its start"))
    with pytest.raises(DenseStreamError, match="seek landed"):
        list(stream)


def test_an_abandoned_stream_releases_a_blocked_producer():
    """A model that stops reading must not stall the decode every other model
    is waiting on."""
    stream = DenseFrameStream(4, 4, maxsize=1)
    stream.attach()
    assert stream.put(0, _clip(1))
    results = []
    producer = threading.Thread(target=lambda: results.append(stream.put(0, _clip(1))))
    producer.start()
    stream.abandon()
    producer.join(timeout=5)
    assert results == [False]


def test_a_stream_nobody_reads_is_given_up_on():
    stream = DenseFrameStream(4, 4, maxsize=1, attach_timeout=0.3)
    assert stream.put(0, _clip(1))
    assert stream.put(0, _clip(1)) is False


def test_the_preprocessor_and_the_model_share_one_stream_per_request():
    request = types.SimpleNamespace()
    first = dense_stream_for(request, "shots", 128, 96)
    assert dense_stream_for(request, "shots", 128, 96) is first
    assert dense_stream_for(types.SimpleNamespace(), "shots", 128, 96) is not first
