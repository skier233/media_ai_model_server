"""The audio embedding worker normalizes what the runner returns.

No artifact and no GPU: the runner is a fake that returns float16, as the
licensed runner does.
"""
import asyncio
import logging

import numpy as np
import torch

from lib.model.ai_audio_embedding_model import AIAudioEmbeddingModel

DIM = 192


class Float16Runner:
    """Returns one float16 embedding of the given norm per input row."""

    def __init__(self, norm):
        self.norm = norm

    def run_raw(self, batch):
        row = torch.linspace(-1.0, 1.0, DIM)
        row = row / row.norm() * self.norm
        return row.repeat(batch.shape[0], 1).to(torch.float16)


class FakeItemFuture(dict):
    async def set_data(self, key, value):
        self[key] = value

    def set_exception(self, error):
        raise error


class FakeItem:
    input_names = ["fbank"]
    output_names = ["embedding"]

    def __init__(self):
        self.item_future = FakeItemFuture(fbank=torch.zeros(1, 40, 80))


def embed(norm, l2_normalize=True):
    model = AIAudioEmbeddingModel.__new__(AIAudioEmbeddingModel)
    model.logger = logging.getLogger("test")
    model.device = "cpu"
    model.model_precision = None
    model.model_file_name = "audioembed"
    model.l2_normalize = l2_normalize
    model.model = Float16Runner(norm)
    item = FakeItem()
    asyncio.run(model.worker_function([item]))
    return item.item_future["embedding"][0]


def test_an_embedding_with_a_large_norm_is_normalized_not_zeroed():
    # 304 is the norm real speech gave; its sum of squares does not fit in float16.
    result = embed(304.0)
    vector = np.asarray(result["vector"])
    assert result["dim"] == DIM
    assert abs(result["norm"] - 1.0) < 1e-3
    assert np.count_nonzero(vector) > DIM - 2


def test_a_small_norm_normalizes_as_before():
    result = embed(20.0)
    assert abs(result["norm"] - 1.0) < 1e-3


def test_without_normalization_the_raw_norm_is_reported():
    result = embed(304.0, l2_normalize=False)
    assert abs(result["norm"] - 304.0) < 1.0
