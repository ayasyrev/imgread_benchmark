"""Explicit imgread paths; decoder errors propagate without a fallback reader."""

import imgread


def read(path):
    return imgread.load_numpy(path, color="rgb", dtype="uint8", backend="auto")


def read_bytes(data):
    return imgread.load_numpy_from_bytes(
        data, color="rgb", dtype="uint8", backend="auto"
    )


def persistent_reader():
    return imgread.Loader(color="rgb", dtype="uint8", backend="auto")


def persistent_reader_bytes():
    """Keep the Loader alive through its bound method, reused by the Dataset."""
    loader = persistent_reader()
    decode = getattr(loader, "decode", None)
    if not callable(decode):
        raise ValueError(
            "imgread missing required API Loader.decode for storage='memory'; "
            "install a build providing it"
        )
    return decode


def fastdct_reader(storage, fastdct):
    supported = getattr(imgread, "supported_backends", None)
    if not callable(supported) or "turbojpeg" not in supported():
        raise ValueError("imgread build does not provide the turbojpeg backend")
    options = {} if fastdct is None else {"fastdct": fastdct}
    try:
        loader = imgread.Loader(
            color="rgb", dtype="uint8", backend="turbojpeg", limits="safe", **options
        )
    except TypeError as exc:
        raise ValueError(f"Unsupported imgread.Loader configuration: {exc}") from exc
    if storage == "memory":
        decode = getattr(loader, "decode", None)
        if not callable(decode):
            raise ValueError("imgread missing required API Loader.decode")
        return decode
    return loader


def attest_worker(worker_id, dataset, reader, directory, expected_sha):
    """Record and verify the Loader used for every sample in this worker."""
    import hashlib
    import json
    import os
    import sys
    import warnings
    from pathlib import Path

    from imgread import _native

    from ..models import FASTDCT_READERS

    if (
        dataset.reader_id != reader
        or dataset.storage != "memory"
        or dataset._reader is not None
    ):
        raise ValueError("expected a fresh memory dataset in the measurement worker")
    mode = FASTDCT_READERS[reader]
    dataset._reader = fastdct_reader(dataset.storage, mode)
    _, args = dataset._reader.__self__.__reduce_ex__(4)
    if args[1:5] != ("rgb", "uint8", "turbojpeg", "safe") or args[6:] != (
        (True,) if mode else ()
    ):
        raise ValueError(f"unexpected Loader settings for {reader}: {args!r}")
    native = Path(_native.__file__).resolve()
    with native.open("rb") as stream:
        actual_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_sha != expected_sha or not native.is_relative_to(
        Path(sys.prefix).resolve()
    ):
        raise ValueError(f"unexpected native module {native} ({actual_sha})")
    try:
        warnings.warn("verify RuntimeWarning policy", RuntimeWarning)
    except RuntimeWarning:
        pass
    else:
        raise ValueError("worker does not turn RuntimeWarning into errors")
    record = dict(
        worker_id=worker_id,
        pid=os.getpid(),
        reader=reader,
        backend=args[3],
        fastdct_argument=mode,
        fastdct_enabled=bool(args[6:]),
        path=str(native),
        sha256=actual_sha,
        prefix=sys.prefix,
        pythonwarnings=os.environ.get("PYTHONWARNINGS"),
    )
    with (Path(directory) / f"worker-{worker_id}.json").open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
