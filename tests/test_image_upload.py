import asyncio
import dataclasses
import io
import json
import tempfile
import time

import numpy as np
import pytest
from PIL import Image

URL = "/v4/analyze/images/upload"
FACES = [{"capability": "detection"}, {"capability": "embedding", "scope": "region"}]


def make_image(fmt="JPEG", size=(1280, 960)):
    pixels = np.random.default_rng(1).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, fmt)
    return buffer.getvalue()


def upload(client, *images, **options):
    files = [("images", (f"file-{index}", data)) for index, data in enumerate(images)]
    return client.post(URL, files=files, data={"request": json.dumps(options)})


def without_ids_and_metrics(value):
    if isinstance(value, dict):
        return {
            key: without_ids_and_metrics(item) for key, item in value.items()
            if key not in ("metrics", "asset_id", "source_asset_id")
        }
    if isinstance(value, list):
        return [without_ids_and_metrics(item) for item in value]
    return value


@pytest.fixture
def created_sources(routes, monkeypatch):
    """Collects the in-memory images of each upload request."""
    sources = []
    original = routes.read_image_upload

    async def recording(request, limits):
        result = await original(request, limits)
        sources.extend(image for image in result.images if isinstance(image, routes.ImageSource))
        return result

    monkeypatch.setattr(routes, "read_image_upload", recording)
    return sources


@pytest.fixture
def limits(routes, monkeypatch):
    def set_limits(**changes):
        monkeypatch.setattr(routes, "upload_limits", dataclasses.replace(routes.upload_limits, **changes))
    return set_limits


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_upload_matches_path_endpoint_for_all_capabilities(client, tmp_path, fmt):
    data = make_image(fmt)
    path = tmp_path / "image"
    path.write_bytes(data)

    by_path = client.post("/v4/analyze/images", json={"paths": [str(path)]})
    by_upload = upload(client, data, ids=["my-id"])

    assert by_path.status_code == by_upload.status_code == 200
    assert without_ids_and_metrics(by_upload.json()) == without_ids_and_metrics(by_path.json())
    result = by_upload.json()["result"][0]
    assert result["asset_id"] == "my-id"
    assert by_path.json()["result"][0]["asset_id"] == str(path)
    assert {"detection", "tagging", "classification"} <= set(result["analysis"]["capabilities"])


def test_face_workflow_runs_only_requested_models(client):
    body = upload(client, make_image(), ids=["face"], want=FACES).json()
    assert set(body["requested_model_names"]) == {"stub_detector", "stub_embedder"}
    analysis = body["result"][0]["analysis"]
    detection = analysis["capabilities"]["detection"]["face_detections"][0]
    assert detection["bbox"] == pytest.approx([0.15, 0.2, 0.35, 0.4667], abs=1e-3)
    assert detection["score"] == pytest.approx(0.9)
    region = analysis["region_branches"]["regions__stub_detector"][0]
    assert region["other"]["detection_index"] == 0
    assert len(region["capabilities"]["embedding"]["face_embeddings"][0]["vector"]) == 3


def test_batch_keeps_order_and_isolates_bad_images(client, created_sources):
    good = make_image()
    truncated = good[: len(good) // 2]
    body = upload(client, good, b"garbage", truncated, good, ids=["a", "b", "c", "d"], want=FACES).json()
    assert [entry["asset_id"] for entry in body["result"]] == ["a", "b", "c", "d"]
    assert ["error" in entry for entry in body["result"]] == [False, True, True, False]
    assert "could not be decoded" in body["result"][2]["error"]
    assert body["metrics"]["image_count"] == 2
    assert all(source.data is None for source in created_sources)


def test_default_ids_and_no_options(client):
    files = [("images", ("same", make_image())), ("images", ("same", make_image()))]
    body = client.post(URL, files=files).json()
    assert [entry["asset_id"] for entry in body["result"]] == ["image-0", "image-1"]


def test_large_upload_is_not_written_to_disk(client, monkeypatch):
    data = make_image("PNG")
    assert len(data) > 1024 * 1024

    def fail(self):
        raise AssertionError("upload was written to disk")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", fail)
    assert upload(client, data, want=FACES).status_code == 200


def test_limits_are_checked_before_model_loading(client, limits, routes, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("models were resolved")

    monkeypatch.setattr(routes, "resolve_request_models", fail)
    data = make_image()

    limits(max_image_bytes=len(data) - 1)
    assert upload(client, data).status_code == 413
    limits(max_image_bytes=len(data), max_images=1)
    assert upload(client, data, data).status_code == 400
    limits(max_images=2, max_request_bytes=len(data))
    assert upload(client, data).status_code == 413
    limits(max_request_bytes=10 * len(data), max_image_pixels=1000)
    response = upload(client, data)
    assert response.status_code == 400 and "megapixels" in response.json()["detail"]


def test_request_limit_applies_without_content_length(client, limits):
    limits(max_request_bytes=1000)
    chunks = (b"x" * 500 for _ in range(5))
    response = client.post(URL, content=chunks, headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert response.status_code in (400, 413)
    head = b'--b\r\nContent-Disposition: form-data; name="images"; filename="f"\r\n\r\n'
    response = client.post(
        URL, content=(part for part in [head] + [b"x" * 500] * 5),
        headers={"Content-Type": "multipart/form-data; boundary=b"},
    )
    assert response.status_code == 413


def test_invalid_requests(client):
    data = make_image(size=(32, 32))
    files = [("images", ("f", data))]
    assert client.post(URL, json={}).status_code == 415
    assert client.post(URL, content=b"x", headers={"Content-Type": "multipart/form-data"}).status_code == 400
    assert client.post(URL, files=[("other", ("f", data))]).status_code == 400
    assert client.post(URL, files=files, data={"request": "{bad"}).status_code == 422
    assert upload(client, data, ids=[]).status_code == 400
    assert upload(client, data, ids=[""]).status_code == 400
    assert upload(client, data, data, ids=["same", "same"]).status_code == 400
    assert upload(client, data, ids=["a\nb"]).status_code == 400
    assert upload(client, data, load_policy="unknown").status_code == 400
    assert upload(client, data, pipeline_name="missing").status_code == 400


def test_timeout_reports_error_and_skips_queued_work(client, created_sources, stub_runner, monkeypatch):
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "0.2")
    monkeypatch.setattr(stub_runner, "delay", 0.5)
    data = make_image(size=(64, 64))
    body = upload(client, *[data] * 8, want=FACES).json()
    assert {entry["error"] for entry in body["result"]} == {"Timed out after 0.2 seconds"}
    assert [entry["asset_id"] for entry in body["result"]] == [f"image-{index}" for index in range(8)]
    assert all(source.data is None for source in created_sources)

    time.sleep(1.5)
    # Only work that had already started may run; the rest of the queue is skipped.
    assert stub_runner.calls <= 2
    monkeypatch.setattr(stub_runner, "delay", 0.0)
    monkeypatch.delenv("REQUEST_TIMEOUT_SECONDS")
    assert "error" not in upload(client, data, want=FACES).json()["result"][0]


def test_failure_and_cancellation_release_images(client, routes, monkeypatch):
    from lib.model.preprocessing_python.image_source import inspect_image
    from lib.server.api_definitions import ImageUploadOptionsV4
    from lib.server.image_upload import ImageUpload

    source = inspect_image("a", make_image(size=(64, 64)), 10_000)
    pending = []

    async def fake_read(request, limits):
        return ImageUpload(ImageUploadOptionsV4(), [source])

    async def never_finishes(data, pipeline_name):
        from lib.async_lib.async_processing import ItemFuture

        pending.append(ItemFuture(None, None))
        return pending[-1]

    class ConnectedRequest:
        async def receive(self):
            await asyncio.Event().wait()

    class DisconnectedRequest:
        async def receive(self):
            await asyncio.sleep(0.01)
            return {"type": "http.disconnect"}

    monkeypatch.setattr(routes, "read_image_upload", fake_read)
    monkeypatch.setattr(routes.server_manager, "get_request_future", never_finishes)

    with pytest.raises(routes.HTTPException) as error:
        asyncio.run(asyncio.wait_for(routes.process_uploaded_images_v4(DisconnectedRequest()), 5))
    assert error.value.status_code == 499
    assert source.data is None and pending[0].future.cancelled()
    source.data = b"x"
    pending.clear()

    async def cancel_request():
        task = asyncio.create_task(routes.process_uploaded_images_v4(ConnectedRequest()))
        while not pending:
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        assert source.data is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_request())
    assert source.data is None and pending[0].future.cancelled()

    source.data = b"x"

    source_two = inspect_image("b", make_image(size=(64, 64)), 10_000)
    pending.clear()

    async def fake_read_two(request, limits):
        return ImageUpload(ImageUploadOptionsV4(), [source, source_two])

    async def fails(data, pipeline_name):
        if pending:
            raise RuntimeError("reloading")
        return await never_finishes(data, pipeline_name)

    monkeypatch.setattr(routes, "read_image_upload", fake_read_two)

    monkeypatch.setattr(routes.server_manager, "get_request_future", fails)
    with pytest.raises(routes.HTTPException) as error:
        asyncio.run(routes.process_uploaded_images_v4(None))
    assert error.value.status_code == 409
    assert source.data is None and source_two.data is None and pending[0].future.cancelled()


def test_detector_fallback_never_opens_an_id_as_a_path(routes, tmp_path):
    from types import SimpleNamespace

    from lib.model.ai_face_detection_model import AIFaceDetectionModel
    from lib.model.preprocessing_python.image_source import inspect_image

    on_disk = tmp_path / "secret.png"
    on_disk.write_bytes(make_image("PNG", (8, 8)))
    source = inspect_image(str(on_disk), make_image("PNG", (20, 10)), 1000)
    item = SimpleNamespace(item_future={"tensor": None, "image_path": source}, input_names=["tensor"])
    image = AIFaceDetectionModel._resolve_image_for_detection(None, item)
    assert tuple(image.shape) == (3, 10, 20)


def test_upload_is_in_openapi_schema(client):
    operation = client.get("/openapi.json").json()["paths"][URL]["post"]
    assert "multipart/form-data" in operation["requestBody"]["content"]


def test_limit_configuration():
    from lib.server.image_upload import UploadLimits

    assert UploadLimits.from_config({}).max_images == 16
    assert UploadLimits.from_config({"image_upload_limits": {"max_images": 3}}).max_images == 3
    with pytest.raises(ValueError, match="max_images"):
        UploadLimits.from_config({"image_upload_limits": {"max_images": 0}})


def test_ids_can_be_ordinary_filenames(client):
    ids = ["Screenshot 3.45.12\u202fPM.png", "\u5199\u771f\u30001.jpg", "\U0001f469\u200d\U0001f4bb"]
    body = upload(client, *[make_image(size=(32, 32))] * 3, ids=ids).json()
    assert [entry["asset_id"] for entry in body["result"]] == ids


def test_blocked_event_loop_does_not_time_out_an_upload(monkeypatch):
    from lib.server import image_upload

    monkeypatch.setattr(image_upload, "_READ_TIMEOUT_SECONDS", 0.2)

    async def scenario():
        loop = asyncio.get_running_loop()
        arrived = asyncio.Event()

        async def stream():
            await arrived.wait()
            yield b"data"

        def block():
            time.sleep(0.4)
            loop.call_soon(arrived.set)

        loop.call_soon(block)
        assert await image_upload._read_chunk(stream()) == b"data"

    asyncio.run(scenario())


def test_malformed_forms(client):
    headers = {"Content-Type": "multipart/form-data; boundary=b"}
    part = b'--b\r\nContent-Disposition: form-data; name="images"; filename="f"\r\n\r\nx\r\n'
    text = b'--b\r\nContent-Disposition: form-data; name="request"\r\n\r\n' + b" " * 1_100_000 + b"\r\n--b--\r\n"
    for body, message in [(b"no boundary", "Invalid"), (part, "incomplete"), (text, "too large"), (b"", "incomplete")]:
        response = client.post(URL, content=body, headers=headers)
        assert response.status_code == 400, response.text
        assert message in response.json()["detail"]


def test_stalled_upload_times_out_and_does_not_count_as_outstanding(routes, monkeypatch):
    from starlette.requests import Request

    from lib.server import image_upload

    monkeypatch.setattr(image_upload, "_READ_TIMEOUT_SECONDS", 0.05)
    middleware = routes.outstanding_requests_middleware
    monkeypatch.setattr(middleware, "outstanding_requests", 1)
    during = []

    async def receive():
        during.append(middleware.outstanding_requests)
        await asyncio.Event().wait()

    scope = {"type": "http", "headers": [(b"content-type", b"multipart/form-data; boundary=b")]}
    with pytest.raises(routes.HTTPException) as error:
        asyncio.run(routes.process_uploaded_images_v4(Request(scope, receive)))
    assert error.value.status_code == 408
    assert during == [0] and middleware.outstanding_requests == 1


def test_file_timeout_keeps_its_own_error(client, routes, monkeypatch):
    from lib.model import image_preprocessor

    def fail(path):
        raise TimeoutError(110, "Connection timed out")

    monkeypatch.setattr(image_preprocessor, "_load_image_tensor", fail)
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "20")
    result = client.post("/v4/analyze/images", json={"paths": ["/x"]}).json()["result"][0]
    assert "Connection timed out" in result["error"]
