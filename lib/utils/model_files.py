"""Which licensed model file a license name opens.

The middle number of a license name (licenseVX.Y or licenseVX.Y.Z) selects the
file format: 0 -> .pt.enc (TorchScript), 1 -> .pt2.enc (torch.export),
2 -> .ep.enc (prebuilt TensorRT), 3 -> .trt.enc (TRT-source: a TensorRT engine
is built on the user's machine, PyTorch everywhere else).
"""

_EXTENSIONS = {0: ".pt.enc", 1: ".pt2.enc", 2: ".ep.enc", 3: ".trt.enc"}
_DEFAULT_EXTENSION = ".pt2.enc"


def licensed_model_extension(license_name):
    """Licensed model file extension for a license name; .pt2.enc when it cannot be parsed."""
    parts = str(license_name or "").split(".")
    if len(parts) == 2:
        minor_part = parts[-1]
    elif len(parts) >= 3:
        minor_part = parts[-2]
    else:
        minor_part = None
    try:
        minor = int(minor_part) if minor_part is not None else 1
    except ValueError:
        minor = 1
    return _EXTENSIONS.get(minor, _DEFAULT_EXTENSION)
