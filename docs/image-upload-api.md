# Image upload API

`POST /v4/analyze/images/upload` analyzes images sent in the request body. The client and the server do not need a shared filesystem. The endpoint uses the same models, pipelines and load policies as `POST /v4/analyze/images`.

## Request

Send `multipart/form-data` with these fields:

| Field | Required | Description |
| --- | --- | --- |
| `images` | Yes | A JPEG, PNG or WebP file. Repeat the field for each image. Each part must have a filename. |
| `request` | No | A JSON object with the analysis options. |

The `request` object accepts the options of `/v4/analyze/images`, except `paths`:

| Option | Default | Description |
| --- | --- | --- |
| `ids` | `image-0`, `image-1`, … | One unique ID for each image, in the same order as the files. Control characters are not permitted. |
| `want` | All active models | The capabilities, categories, scopes or models to run. |
| `load_policy` | `use_loaded` | See `load_policies` in `GET /v4/capabilities`. |
| `pipeline_name` | Default image pipeline | The image pipeline to use. |
| `threshold` | Model default | The minimum confidence. |
| `return_confidence` | `true` | Include confidence values. |
| `categories_to_skip` | None | Categories to leave out. |

## Example: detect faces and get embeddings

```sh
curl http://localhost:8000/v4/analyze/images/upload \
  -F 'images=@photo.jpg' \
  -F 'request={"ids": ["photo-1"], "want": [{"capability": "detection"}, {"capability": "embedding", "scope": "region"}]}'
```

## Response

The response has the structure of `/v4/analyze/images`. The `result` list is in the order of the submitted files, and `asset_id` contains your ID. This example is shortened:

```json
{
  "result": [
    {
      "asset_id": "photo-1",
      "analysis": {
        "capabilities": {
          "detection": {
            "face_detections": [{"bbox": [0.15, 0.2, 0.35, 0.47], "score": 0.9}]
          }
        },
        "region_branches": {
          "regions__face_detector": [
            {
              "capabilities": {"embedding": {"face_embeddings": [{"vector": [0.01, 0.02], "norm": 21.4}]}},
              "other": {"detection_index": 0}
            }
          ]
        }
      }
    }
  ]
}
```

- `bbox` is `[x1, y1, x2, y2]`, as fractions of the image width and height.
- `detection_index` is the position of the related face in the detection list.

The server applies the EXIF orientation before the analysis, so boxes match the image as viewers show it. `/v4/analyze/images` ignores EXIF orientation. The two endpoints can thus give different results for a rotated photo.

## Errors

If one image fails, the other images continue. The failed image has an `error` in its place in `result`:

```json
{"asset_id": "photo-2", "error": "Unsupported or corrupt image. Supported formats: JPEG, PNG, WebP"}
```

| Status | Cause |
| --- | --- |
| 400 | The form, IDs or options are not valid, there are too many images, or the server cannot read any image header. |
| 408 | The client stopped sending data for 30 seconds. |
| 409 | The requested models are not active, or the pipelines are reloading. |
| 413 | An image or the request has too many bytes. |
| 415 | The request is not `multipart/form-data`. |
| 422 | The `request` field is not valid JSON or has incorrect types. |
| 503 | The GPU had a fatal error and the response has `restart_required: true`. Restart the server; a retry does not help. |

Animated WebP images are not supported.

## Limits

Set the limits in `config/config.yaml`, then restart the server. These are the defaults:

```yaml
image_upload_limits:
  max_image_mb: 20
  max_images: 16
  max_request_mb: 100
  max_image_megapixels: 50
```

The server checks all limits before it loads models or decodes pixels. The largest effective value of `max_image_megapixels` is 178.

Set the `REQUEST_TIMEOUT_SECONDS` environment variable to limit the analysis time. The time starts when the server queues the batch, thus it includes the time that an image waits for other images.

## Privacy

The server keeps uploaded files in memory and does not write them to disk. It releases the files when the request ends, including after an error or timeout. If the client disconnects during the analysis, the server stops the remaining work. Decoded image data can stay in memory for a short time after the request. Logs contain your IDs, so do not put private data in them.
