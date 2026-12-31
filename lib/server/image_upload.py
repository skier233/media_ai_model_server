"""Parsing and validation for multipart image uploads."""

import asyncio
import unicodedata
from dataclasses import dataclass
from typing import List, Union

from fastapi import HTTPException, Request
from pydantic import ValidationError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from lib.model.preprocessing_python.image_source import ImageSource, inspect_image
from lib.server.api_definitions import ImageUploadOptionsV4

_MB = 1024 * 1024
_MAX_ID_LENGTH = 512
_MAX_TEXT_FIELD_BYTES = _MB
_READ_TIMEOUT_SECONDS = 30

DEFAULT_UPLOAD_LIMITS = {
    "max_image_mb": 20,
    "max_images": 16,
    "max_request_mb": 100,
    "max_image_megapixels": 50,
}


@dataclass(frozen=True)
class UploadLimits:
    max_image_bytes: int
    max_images: int
    max_request_bytes: int
    max_image_pixels: int

    @classmethod
    def from_config(cls, config) -> "UploadLimits":
        values = {**DEFAULT_UPLOAD_LIMITS, **(config.get("image_upload_limits") or {})}
        for name in DEFAULT_UPLOAD_LIMITS:
            if isinstance(values[name], bool) or not isinstance(values[name], (int, float)) or values[name] <= 0:
                raise ValueError(f"image_upload_limits.{name} must be a positive number")
        return cls(
            max_image_bytes=int(values["max_image_mb"] * _MB),
            max_images=int(values["max_images"]),
            max_request_bytes=int(values["max_request_mb"] * _MB),
            max_image_pixels=int(values["max_image_megapixels"] * 1_000_000),
        )


@dataclass(frozen=True)
class RejectedImage:
    asset_id: str
    error: str


@dataclass
class ImageUpload:
    options: ImageUploadOptionsV4
    # In submission order.
    images: List[Union[ImageSource, RejectedImage]]


class _UploadParser(MultiPartParser):
    """Starlette's parser, plus a text field limit and a check for a complete form."""

    complete = False

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        part = self._current_part
        if part.file is None and len(part.data) + end - start > _MAX_TEXT_FIELD_BYTES:
            raise MultiPartException("Text field is too large")
        super().on_part_data(data, start, end)

    def on_end(self) -> None:
        self.complete = True
        super().on_end()


async def read_image_upload(request: Request, limits: UploadLimits) -> ImageUpload:
    """Read a multipart upload into memory and check every image header.

    Problems with the request raise ``HTTPException``. A problem with one image
    becomes a ``RejectedImage``, unless no image in the request is usable.
    """
    form = await _parse_form(request, limits)
    try:
        options = _parse_options(form.getlist("request"))
        files = form.getlist("images")
        if not files:
            raise HTTPException(400, "At least one 'images' file is required")
        if not all(isinstance(item, UploadFile) for item in files):
            raise HTTPException(400, "Each 'images' part must be a file with a filename")
        ids = _resolve_ids(options.ids, len(files))
        for asset_id, item in zip(ids, files):
            if item.size > limits.max_image_bytes:
                raise HTTPException(
                    413, f"Image '{asset_id}' exceeds the limit of {limits.max_image_bytes / _MB:g} MB"
                )
        payloads = [await item.read() for item in files]
    finally:
        await form.close()

    images = await asyncio.to_thread(_inspect_all, ids, payloads, limits.max_image_pixels)
    if all(isinstance(image, RejectedImage) for image in images):
        raise HTTPException(400, "; ".join(f"{image.asset_id}: {image.error}" for image in images))
    return ImageUpload(options=options, images=images)


async def _read_chunk(stream):
    """Return the next body chunk, or None at the end of the body."""
    read = asyncio.ensure_future(anext(stream, None))
    try:
        # Several short waits: if model loading blocks the event loop, only one
        # of them expires before the data that arrived meanwhile is read.
        for _ in range(10):
            done, _pending = await asyncio.wait({read}, timeout=_READ_TIMEOUT_SECONDS / 10)
            if done:
                return read.result()
        raise HTTPException(408, "Timed out waiting for upload data")
    finally:
        read.cancel()


async def _parse_form(request: Request, limits: UploadLimits):
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type != "multipart/form-data":
        raise HTTPException(415, "Content-Type must be multipart/form-data")

    too_large = HTTPException(413, f"Request exceeds the limit of {limits.max_request_bytes / _MB:g} MB")
    declared_length = request.headers.get("content-length", "")
    if declared_length.isdigit() and int(declared_length) > limits.max_request_bytes:
        raise too_large

    async def limited_stream():
        received = 0
        stream = request.stream()
        while True:
            chunk = await _read_chunk(stream)
            if chunk is None:
                return
            received += len(chunk)
            if received > limits.max_request_bytes:
                raise too_large
            yield chunk

    parser = _UploadParser(request.headers, limited_stream(), max_files=limits.max_images, max_fields=10)
    # Starlette moves larger files to disk. The body is already capped at this
    # size, so uploads always stay in memory.
    parser.max_file_size = limits.max_request_bytes
    try:
        form = await parser.parse()
    except MultiPartException as exc:
        raise HTTPException(400, exc.message) from exc
    except ValueError as exc:  # Includes python-multipart's parse errors.
        raise HTTPException(400, f"Invalid multipart form: {exc}") from exc
    if not parser.complete:
        await form.close()
        raise HTTPException(400, "The multipart form is incomplete")
    return form


def _parse_options(fields) -> ImageUploadOptionsV4:
    if not fields:
        return ImageUploadOptionsV4()
    if len(fields) > 1 or not isinstance(fields[0], str):
        raise HTTPException(400, "'request' must be a single JSON text field")
    try:
        return ImageUploadOptionsV4.model_validate_json(fields[0])
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False, include_input=False)) from exc


def _resolve_ids(ids, count) -> List[str]:
    if ids is None:
        return [f"image-{index}" for index in range(count)]
    if len(ids) != count:
        raise HTTPException(400, f"'ids' has {len(ids)} entries for {count} images")
    if len(set(ids)) != count or not all(0 < len(value) <= _MAX_ID_LENGTH for value in ids):
        raise HTTPException(400, f"'ids' must be unique and between 1 and {_MAX_ID_LENGTH} characters long")
    # IDs appear in log lines, so they must not contain control or line-break characters.
    if any(unicodedata.category(char) in ("Cc", "Zl", "Zp") for value in ids for char in value):
        raise HTTPException(400, "'ids' must not contain control characters")
    return list(ids)


def _inspect_all(ids, payloads, max_pixels):
    images = []
    for asset_id, data in zip(ids, payloads):
        try:
            images.append(inspect_image(asset_id, data, max_pixels))
        except ValueError as exc:
            images.append(RejectedImage(asset_id, str(exc)))
    return images
