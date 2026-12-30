import asyncio
import os
import shutil
import sys
import time

import numpy as np
import pytest
import yaml

# The server resolves ./models and ./config relative to the working directory.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

# Stub models for tests that run the real server app and pipelines on CPU.
_COMMON = {"model_version": 1.0, "device": "cpu", "model_precision": "float32"}
_MODELS = {
    "stub_detector": {
        "type": "face_torch_export", "face_model_role": "detection", "model_category": ["face_detections"],
        "model_capabilities": ["detection"], "supported_target_scopes": ["asset", "frame"], "model_image_size": 640,
    },
    "stub_embedder": {
        "type": "face_torch_export", "face_model_role": "embedding", "model_category": ["face_embeddings"],
        "model_capabilities": ["embedding"], "supported_target_scopes": ["region"], "model_image_size": 112,
    },
    "stub_tagger": {
        "type": "model", "model_category": ["stub_tags"], "model_capabilities": ["tagging"],
        "supported_target_scopes": ["asset", "frame"], "model_image_size": 64,
    },
    "stub_classifier": {
        "type": "model", "model_category": ["stub_classes"], "model_capabilities": ["classification"],
        "supported_target_scopes": ["asset", "frame"], "model_image_size": 64, "full_image_model": True,
    },
}


class StubRunner:
    delay = 0.0
    calls = 0

    def __init__(self, name):
        self.name = name

    def run_raw_multi_output(self, tensor):
        type(self).calls += 1
        time.sleep(self.delay)
        if self.name == "stub_embedder":
            return [np.array([[float(tensor.mean()), float(tensor[0, 0].mean()), 1.0]])]
        # SCRFD layout: scores then box distances for strides 8, 16 and 32.
        # One face centred on (160, 160) in the 640 px detector input.
        scores, boxes = [], []
        for stride in (8, 16, 32):
            count = (640 // stride) ** 2 * 2
            score = np.zeros((count, 1), np.float32)
            if stride == 32:
                score[(5 * 20 + 5) * 2] = 0.9
            scores.append(score)
            boxes.append(np.full((count, 4), 2.0, np.float32))
        return scores + boxes


@pytest.fixture(scope="module")
def routes(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("server")
    shutil.copytree(os.path.join(REPO_ROOT, "config"), workdir / "config")
    for name, config in _MODELS.items():
        path = workdir / "config" / "models" / f"{name}.yaml"
        path.write_text(yaml.safe_dump({"model_file_name": name, **_COMMON, **config}))
    (workdir / "config" / "active_ai.yaml").write_text(yaml.safe_dump({"active_ai_models": list(_MODELS)}))

    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(workdir)
        # The server middleware reads the event loop at import, and asyncio
        # tests that ran earlier leave none set.
        asyncio.set_event_loop(asyncio.new_event_loop())
        from lib.model.ai_face_detection_model import AIFaceDetectionModel
        from lib.model.ai_face_embedding_model import AIFaceEmbeddingModel
        from lib.model.ai_tagging_model import AITaggingModel
        from lib.server import server_manager

        async def load_stub(self):
            self.model = StubRunner(self.model_file_name)

        async def tag_stub(self, data):
            for item in data:
                mean = float(item.item_future[item.input_names[0]].mean())
                for output in item.output_names:
                    await item.item_future.set_data(output, [(self.model_file_name, mean)])

        for model_class in (AIFaceDetectionModel, AIFaceEmbeddingModel, AITaggingModel):
            patch.setattr(model_class, "load", load_stub)
        patch.setattr(AITaggingModel, "worker_function", tag_stub)
        patch.setattr(server_manager, "get_latest_release_version", lambda logger: None)

        from lib.server import routes as routes_module

        yield routes_module


@pytest.fixture(scope="module")
def running_client(routes):
    # One client for all tests: pipelines belong to the event loop that loaded them.
    from fastapi.testclient import TestClient

    with TestClient(routes.app) as test_client:
        yield test_client


@pytest.fixture
def client(running_client, monkeypatch):
    monkeypatch.setattr(StubRunner, "delay", 0.0)
    monkeypatch.setattr(StubRunner, "calls", 0)
    return running_client


@pytest.fixture
def stub_runner():
    return StubRunner
