"""Explicit file/bytes paths; capability probes run in disposable subprocesses."""

import importlib
import json
import os
import subprocess
import sys
from dataclasses import asdict

from ..models import FASTDCT_READERS, READER_IDS, ReaderInfo, validate_storage

_DESCRIPTIONS = (
    "Pillow convert RGB → ndarray",
    "torchvision decode_image RGB → Tensor",
    "OpenCV direct RGB → ndarray",
    "OpenCV BGR + cvtColor → ndarray",
    "imgread RGB → ndarray (files or encoded bytes)",
    "Persistent imgread.Loader RGB → ndarray (files or encoded bytes)",
    *(
        "TurboJPEG RGB with default Loader arguments"
        if value is None
        else f"TurboJPEG RGB with fastdct={value}"
        for value in FASTDCT_READERS.values()
    ),
)


def get_reader(reader_id, storage="files"):
    validate_storage(reader_id, storage)
    if reader_id in FASTDCT_READERS:
        from .imgread import fastdct_reader

        return fastdct_reader(storage, FASTDCT_READERS[reader_id])
    paths = {
        "pil-rgb": ("pillow", "read"),
        "torchvision-rgb": ("torchvision", "read"),
        "cv2-rgb": ("opencv", "read_rgb"),
        "cv2-bgr-cvtcolor": ("opencv", "read_bgr_cvtcolor"),
        "imgread-rgb": ("imgread", "read"),
        "imgread-loader-rgb": ("imgread", "persistent_reader"),
    }
    if reader_id not in paths:
        raise ValueError(f"Unknown reader {reader_id}")
    module, name = paths[reader_id]
    if storage == "memory":
        name += "_bytes"
    reader = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    return reader() if reader_id == "imgread-loader-rgb" else reader


def check_runtime(reader_id, storage="files"):
    import torch
    import torchvision

    versions = (torch.__version__.split("+")[0], torchvision.__version__.split("+")[0])
    supported = {("2.10.0", "0.25.0")}
    if reader_id in FASTDCT_READERS:
        supported.add(("2.14.1", "0.29.1"))
    if versions not in supported:
        pairs = " or ".join(
            f"torch=={t} and torchvision=={v}" for t, v in sorted(supported)
        )
        raise ValueError(f"dataloader requires {pairs}")
    if reader_id.startswith("cv2"):
        import cv2

        flags = (
            ["IMREAD_IGNORE_ORIENTATION", "IMREAD_COLOR_RGB"]
            if reader_id == "cv2-rgb"
            else [
                "IMREAD_IGNORE_ORIENTATION",
                "IMREAD_COLOR",
                "COLOR_BGR2RGB",
                "cvtColor",
            ]
        )
        for flag in flags:
            if not hasattr(cv2, flag):
                raise ValueError(f"cv2 missing required API {flag}")
        version = cv2.__version__
    elif reader_id.startswith("imgread"):
        import imgread

        required = (
            ("Loader",)
            if reader_id == "imgread-loader-rgb" or reader_id in FASTDCT_READERS
            else ("load_numpy", "load_numpy_from_bytes")
        )
        for name in required:
            if not callable(getattr(imgread, name, None)):
                raise ValueError(
                    f"imgread missing required API {name}; install a build providing it"
                )
        version = imgread.__version__
    elif reader_id == "pil-rgb":
        import PIL

        version = PIL.__version__
    else:
        from torchvision.io import decode_image
        import inspect

        if "apply_exif_orientation" not in inspect.signature(decode_image).parameters:
            raise ValueError("torchvision decode_image missing orientation control")
        from torchvision.extension import _HAS_OPS

        if not _HAS_OPS or not hasattr(torch.ops.image, "decode_image"):
            raise ValueError("torchvision CPU image operations unavailable")
        version = torchvision.__version__
    get_reader(reader_id, storage)
    return ReaderInfo(
        reader_id, _DESCRIPTIONS[READER_IDS.index(reader_id)], True, version=version
    )


def probe_reader(reader_id, storage="files"):
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "from imgread_benchmark.dataloader.readers import _probe; _probe()",
                reader_id,
                storage,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
        )
        if completed.returncode:
            raise ValueError(completed.stderr.strip() or "probe failed")
        return ReaderInfo(**json.loads(completed.stdout))
    except Exception as exc:
        return ReaderInfo(
            reader_id, _DESCRIPTIONS[READER_IDS.index(reader_id)], False, str(exc)
        )


def _probe():
    reader_id = sys.argv[1]
    try:
        result = check_runtime(reader_id, sys.argv[2])
    except Exception as exc:
        result = ReaderInfo(
            reader_id,
            _DESCRIPTIONS[READER_IDS.index(reader_id)],
            False,
            f"{type(exc).__name__}: {exc}; install the dataloader extra",
        )
    print(json.dumps(asdict(result)))


def list_readers(storage="files"):
    return tuple(probe_reader(reader, storage) for reader in READER_IDS)
