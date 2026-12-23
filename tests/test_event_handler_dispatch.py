"""A key dispatches each model it completes exactly once.

A model that is skipped for a request sets its outputs while it is being
queued. When the same key feeds both that model and a consumer of its output
(a detector and the step that turns its detections into region targets both
read the detector's input tensor), the consumer used to be queued twice: once
by the skipped model's output and once more by the original key. Its second
run found the frame's region source already released and failed the frame, so
a request naming only some of the per-frame models returned empty frames.
"""
import pytest

from lib.async_lib.async_processing import ItemFuture, Skip
from lib.pipeline.pipeline import ModelWrapper, Pipeline


class _Skipped:
    """Stands in for a ModelProcessor whose model the request did not name."""

    def __init__(self, outputs):
        self.outputs = outputs
        self.queued = 0

    async def add_to_queue(self, item):
        self.queued += 1
        for output in self.outputs:
            await item.item_future.set_data(output, Skip("not_requested"))


class _Recorder:
    def __init__(self):
        self.queued = 0

    async def add_to_queue(self, item):
        self.queued += 1


def _pipeline(wrappers):
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.output = "results"
    pipeline.models = wrappers
    pipeline._rebuild_input_index()
    return pipeline


@pytest.mark.asyncio
async def test_consumer_of_a_skipped_models_output_is_dispatched_once():
    detector = _Skipped(["detections"])
    region_targets = _Recorder()
    pipeline = _pipeline([
        ModelWrapper(detector, ["detector_input", "threshold"], ["detections"]),
        ModelWrapper(region_targets, ["detections", "region_source", "detector_input"], ["region_targets"]),
    ])

    await ItemFuture.create(
        None,
        {"threshold": 0.5, "region_source": object(), "detector_input": object()},
        pipeline.event_handler,
    )

    assert detector.queued == 1
    assert region_targets.queued == 1


@pytest.mark.asyncio
async def test_models_already_complete_are_all_dispatched():
    first, second = _Recorder(), _Recorder()
    pipeline = _pipeline([
        ModelWrapper(first, ["frame", "threshold"], ["a"]),
        ModelWrapper(second, ["frame", "threshold"], ["b"]),
    ])

    await ItemFuture.create(None, {"threshold": 0.5, "frame": object()}, pipeline.event_handler)

    assert first.queued == 1
    assert second.queued == 1
