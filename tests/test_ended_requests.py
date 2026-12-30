import asyncio

import pytest

from lib.async_lib.async_processing import ItemFuture, ModelProcessor, QueueItem
from lib.model.model import Model
from lib.model.skip_input import Skip


@pytest.mark.asyncio
async def test_children_of_an_ended_request_are_skipped_and_finish():
    async def handler(item_future, key):
        if key == "output":
            item_future.close_future(item_future[key])

    root = ItemFuture(None, handler)
    child = await ItemFuture.create(root, {"input": 1}, handler)
    processor = ModelProcessor(Model({}))
    processor.is_ai_model = True

    await processor.add_to_queue(QueueItem(child, ["input"], ["output"]))
    queued = processor.queue.get_nowait()
    root.future.cancel()

    batch = []
    assert await processor.batch_data_append_with_skips(batch, queued)
    assert batch == []
    # Video frame permits are only returned when the child future finishes.
    result = await asyncio.wait_for(child, 1)
    assert isinstance(result, Skip) and result.reason == "request_ended"
