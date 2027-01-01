# TensorRT for RTX: prebuilt engines (test branch `tensorrt-rtx`)

This branch ships a **prebuilt** TensorRT engine that runs on every supported RTX GPU. The other paths work differently:

- The standard `.trt.enc` path builds an engine on each user's PC at first load.
- The old `_trt2120_win.ep.enc` engines only run on the GPU family and TensorRT version that built them.

| | this branch (TensorRT for RTX) | `.trt.enc` (standard TensorRT) |
|---|---|---|
| What is shipped | the engine (`<name>.ep.enc`) | the exported program; the PC builds the engine |
| GPUs | RTX 30 series and newer (compute capability 8.6, 8.9, 12.0, 12.1) | GTX 16 / RTX 20 series and newer |
| First start on a PC | the first call at each batch size finishes the kernels (about 1–2 s) | about 30–40 s build per model |
| Later starts | kernels come from `models/trt_cache/*.rtxcache` | engine comes from `models/trt_cache/*.trt` |
| Environment | `torch-tensorrt-rtx` (torch 2.15) | `torch-tensorrt` (torch 2.12) |

Measured on one RTX 3090 (2027-01-01, free card), against a standard engine built on that same card:

- **Speed:** equal at batch 1, about 8–14% slower at batch 8–32.
- **Card memory:** about half as much once loaded.
- **Accuracy:** the actions_40 engine passes the runner's build check (centered cosine 0.974; the runner requires at least 0.90).

## What is in the branch

- `install/requirements-rtx.txt` and `install/environment-windows-rtx.yml`: a separate conda environment, `ai_model_server_rtx`.
  - One environment cannot hold both `torch-tensorrt` and `torch-tensorrt-rtx`.
- `dist/ai_processing-0.0.0-cp312-cp312-win_amd64.whl`: the runner from ai_processing branch `tensorrt-rtx`.
  - Under TensorRT for RTX, the prebuilt path (`.ep.enc`) keeps a runtime cache next to the model.
  - There is one cache file per model, GPU and TensorRT-RTX version.
  - The runner saves it after the first run at each batch size.
  - Under standard TensorRT nothing changes.
- `scripts/compare_engines.py` (see below).

The model is not in git, like every other model. It ships as `actions_40_win_trtrtx171.zip`:
- `config/models/actions_40_trtrtx171_win.yaml`: actions_40 as a prebuilt TensorRT-RTX 1.7.1 engine, opened by `licenseV2.2.1`. It covers batch 1–32 (the config's `max_model_batch_size`).
- `models/actions_40_trtrtx171_win.ep.enc` (801 MB, legacy encryption under V2.2.1) and `.tags.txt`.

## Test it on another PC (Windows, RTX 30 series or newer)

1. Check out this branch, or copy the branch's server folder.
2. Create the environment: `conda env create -f install/environment-windows-rtx.yml`. This takes about 5 GB.
3. Extract `actions_40_win_trtrtx171.zip` into the server folder. It adds:
   - `config/models/actions_40_trtrtx171_win.yaml`;
   - `models/actions_40_trtrtx171_win.ep.enc` and `.tags.txt`.
4. Make sure `models/` has a `licenseV2.2.1.lic` for this PC, and the `actions_40.pt2.enc` + `licenseV1.1.2.lic` used for the comparison.
5. Stop the server and anything else that uses the GPU.
6. Run: `conda activate ai_model_server_rtx`.
7. Run: `python scripts/compare_engines.py models/actions_40.pt2.enc:licenseV1.1.2 models/actions_40_trtrtx171_win.ep.enc:licenseV2.2.1`
8. Optional: run the same command with `models/actions_40.trt.enc:licenseV2.3.1` in the normal `ai_model_server` environment. This gives standard TensorRT built on that PC for comparison.
9. Send back the `compare_engines_<time>.json` files.

To use it in the server, put `actions_40_trtrtx171_win` in `config/active_ai.yaml` and start `python server.py` in `ai_model_server_rtx`.

## What the results answer

- **Does the engine from the RTX 3090 load and run on this GPU?** A load error names the TensorRT-RTX problem.
- **Accuracy:** `vs_reference` compares it with the PyTorch model. A good engine has centered cosine at least 0.9, and few decisions differ.
- **First start:** start 1 makes the runtime cache, so its `first_call_s` includes the on-GPU kernel step. Start 2 reads the cache.
- **Speed:** compare `img_per_s` with the PyTorch model, and with a standard `.trt.enc` engine built on the same PC.

## Reference: the same script on the RTX 3090 that built the engine (2027-01-01, card free)

| model | start 1 (load, first b1 call) | start 2 | img/s b1 / b8 / b24 / b32 | vs PyTorch |
|---|---|---|---|---|
| `actions_40.pt2.enc` (PyTorch) | 6.6 s, 0.25 s | 6.4 s, 0.27 s | 30 / 36 / 39 / 38 | reference |
| `actions_40.trt.enc` (standard TensorRT, built on this PC) | **64.0 s**, 0.02 s | 5.6 s, 0.06 s | 69 / 75–80 / 78–79 / 78 | centered 0.998, 0 of 432 decisions differ |
| `actions_40_trtrtx171_win.ep.enc` (TensorRT for RTX) | 6.0 s, 2.06 s | 5.6 s, 0.13 s | 64–68 / 69–70 / 65–66 / 63–64 | centered 0.985, 0 of 432 decisions differ |

- The runner copies each batch from the CPU and back, so these speeds are lower than those of the engine alone (about 105 img/s at batch 8–32).
- The server tests pass in `ai_model_server_rtx` (240 of 241; with pytest and pytest-asyncio added).
  - The one failure compares `models\shots.labels.json` with `models/shots.labels.json`: a Windows path separator in the test, not related to this branch.
