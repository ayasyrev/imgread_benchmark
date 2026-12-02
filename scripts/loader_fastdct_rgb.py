"""Verify the public fastdct option against release RGB and native djpeg output."""

import argparse
import hashlib
import inspect
import io
import json
import os
import platform
import subprocess
import tempfile
import warnings
from pathlib import Path

import imgread
import numpy as np
from PIL import Image


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def check_owned_rgb(array, shape):
    if (
        not isinstance(array, np.ndarray)
        or array.shape != tuple(shape)
        or array.dtype != np.uint8
        or not array.flags.c_contiguous
        or not array.flags.writeable
    ):
        raise ValueError(f"expected writable C-contiguous RGB uint8 {tuple(shape)}")


def load_store(path):
    index = read_json(path / "index.json")
    buffers, offset = [], 0
    with (path / "data.bin").open("rb") as stream:
        for ordinal, entry in enumerate(index["entries"]):
            if (
                entry["ordinal"] != ordinal
                or entry["offset"] != offset
                or entry["length"] <= 0
            ):
                raise ValueError("invalid packed offsets")
            data = stream.read(entry["length"])
            if len(data) != entry["length"] or sha256(data) != entry["sha256"]:
                raise ValueError("encoded payload hash mismatch")
            buffers.append(data)
            offset += len(data)
        if stream.read(1) or offset != index["payload_bytes"]:
            raise ValueError("encoded payload length mismatch")
    return buffers


def load_data(args):
    if args.manifest:
        entries = read_json(args.manifest)["entries"]
        buffers = [Path(e["path"]).read_bytes() for e in entries]
        shapes = [(e["header"]["height"], e["header"]["width"], 3) for e in entries]
        source = args.manifest
    else:
        source = args.store / "index.json"
        buffers = load_store(args.store)
        geometry = read_json(args.store.parents[2] / "manifest.json")
        shapes = [tuple(e["shape"]) for e in geometry["entries"]]
    if not buffers or len(shapes) != len(buffers):
        raise ValueError("inconsistent source corpus")
    digest = hashlib.sha256()
    for shape, data in zip(shapes, buffers, strict=True):
        digest.update(json.dumps(shape).encode())
        digest.update(hashlib.sha256(data).digest())
    return (
        buffers,
        shapes,
        dict(
            source=str(source.resolve()),
            index_sha256=sha256(source.read_bytes()),
            ordered_encoded_sha256=digest.hexdigest(),
            images=len(buffers),
        ),
    )


def native_identity():
    import imgread._native as native

    p = Path(native.__file__).resolve()
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        imgread=imgread.__version__,
        native_file=str(p),
        native_sha256=sha256(p.read_bytes()),
        pid=os.getpid(),
    )


def release_reference(args):
    if (
        imgread.__version__ != "0.3.0"
        or "fastdct" in inspect.signature(imgread.Loader).parameters
    ):
        raise ValueError("generate the reference with the released imgread 0.3.0")
    buffers, shapes, corpus = load_data(args)
    decode = imgread.Loader(backend="turbojpeg").decode
    hashes = []
    for encoded, shape in zip(buffers, shapes, strict=True):
        pixels = decode(encoded)
        check_owned_rgb(pixels, shape)
        hashes.append(sha256(pixels))
    return dict(corpus=corpus, rgb_sha256=hashes)


def corpus_check(args):
    buffers, shapes, corpus = load_data(args)
    release = read_json(args.release)
    if any(
        release["corpus"][key] != corpus[key]
        for key in ("images", "ordered_encoded_sha256")
    ):
        raise ValueError(f"wrong input corpus for {args.release}: {corpus}")

    omitted = imgread.Loader().decode
    ordinary = imgread.Loader(fastdct=False).decode
    native = imgread.Loader(backend="turbojpeg", fastdct=False).decode
    fast = imgread.Loader(fastdct=True).decode
    native_fast = imgread.Loader(backend="turbojpeg", fastdct=True).decode
    records = []
    unchanged = 0
    for ordinal, (encoded, shape, expected) in enumerate(
        zip(buffers, shapes, release["rgb_sha256"], strict=True)
    ):
        for name, run in (
            ("omitted", omitted),
            ("false", ordinary),
            ("native", native),
        ):
            pixels = run(encoded)
            check_owned_rgb(pixels, shape)
            if sha256(pixels) != expected:
                raise ValueError(f"{name} differs from release at {ordinal}")
        fast_pixels = fast(encoded)
        check_owned_rgb(fast_pixels, shape)
        native_pixels = native_fast(encoded)
        check_owned_rgb(native_pixels, shape)
        if not np.array_equal(fast_pixels, native_pixels):
            raise ValueError(f"auto and turbojpeg fastdct differ at {ordinal}")
        fast_hash = sha256(fast_pixels)
        unchanged += fast_hash == expected
        records.append(
            dict(
                ordinal=ordinal,
                jpeg_sha256=sha256(encoded),
                rgb_sha256=expected,
                fast_rgb_sha256=fast_hash,
            )
        )
    return dict(
        corpus=corpus,
        release=str(args.release.resolve()),
        release_sha256=sha256(args.release.read_bytes()),
        release_environment=release["environment"],
        release_exact=len(records),
        fast_backend_exact=len(records),
        fast_unchanged=unchanged,
        records=records,
    )


def djpeg_rgb(exe, jpeg, fastdct):
    raw = subprocess.run(
        [str(exe), "-rgb", "-dct", "fast" if fastdct else "int", str(jpeg)],
        capture_output=True,
        check=True,
        timeout=5,
    ).stdout
    with Image.open(io.BytesIO(raw)) as image:
        return np.asarray(image.convert("RGB"))


def check_entry_points(source, data, reference, backend, fastdct, color):
    loader = imgread.Loader([source], backend=backend, fastdct=fastdct, color=color)
    expected = reference if color == "rgb" else reference[:, :, ::-1]
    for image in (loader(source), loader[0], loader.decode(data)):
        check_owned_rgb(image, expected.shape)
        np.testing.assert_array_equal(image, expected)


def check_fallback(source, cmyk, fast_expected):
    fallback_expected = imgread.Loader(backend="image").decode(cmyk)
    for backend in ("auto", "turbojpeg"):
        decode = imgread.Loader(backend=backend, fastdct=True).decode
        np.testing.assert_array_equal(decode(source), fast_expected)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", RuntimeWarning)
            actual = decode(cmyk)
        if len(seen) != 1 or seen[0].category is not RuntimeWarning:
            raise ValueError(f"{backend}: expected a fallback warning, got {seen}")
        np.testing.assert_array_equal(actual, fallback_expected)
        np.testing.assert_array_equal(decode(source), fast_expected)
    return sha256(fallback_expected)


def oracle_check(args):
    exe = args.djpeg.resolve(strict=True)
    cjpeg = exe.with_name("cjpeg-static").resolve(strict=True)
    rng = np.random.default_rng(20261201)
    samples = []
    distinguishable = 0
    with tempfile.TemporaryDirectory(prefix="fastdct-oracle-") as scratch:
        source = Path(scratch) / "fixture.jpg"
        for mode, subsampling, progressive, quality in (
            ("RGB", 2, False, 90),
            ("RGB", 1, False, 98),
            ("RGB", 0, False, 100),
            ("RGB", 2, True, 98),
            ("L", 0, False, 98),
        ):
            shape = (43, 37, 3) if mode == "RGB" else (43, 37)
            pixels = rng.integers(0, 256, shape, np.uint8)
            Image.fromarray(pixels).save(
                source,
                format="JPEG",
                quality=quality,
                subsampling=subsampling,
                progressive=progressive,
            )
            encoded = source.read_bytes()
            ordinary = djpeg_rgb(exe, source, False)
            fast = djpeg_rgb(exe, source, True)
            distinct = not np.array_equal(ordinary, fast)
            distinguishable += distinct
            for fastdct, reference in ((False, ordinary), (True, fast)):
                for backend in ("auto", "turbojpeg"):
                    for color in ("rgb", "bgr"):
                        check_entry_points(
                            source, encoded, reference, backend, fastdct, color
                        )
            sample = dict(
                mode=mode,
                subsampling=subsampling,
                progressive=progressive,
                quality=quality,
                jpeg_sha256=sha256(encoded),
                distinct=distinct,
                int_rgb_sha256=sha256(ordinary),
                fast_rgb_sha256=sha256(fast),
            )
            if distinct and distinguishable == 1:
                cmyk = io.BytesIO()
                Image.new("CMYK", (18, 19), (31, 73, 139, 7)).save(cmyk, format="JPEG")
                sample["fallback_rgb_sha256"] = check_fallback(
                    encoded, cmyk.getvalue(), fast
                )
            samples.append(sample)
        ppm = Path(scratch) / "lossless.ppm"
        expected = rng.integers(0, 256, (31, 29, 3), np.uint8)
        Image.fromarray(expected).save(ppm)
        encoded = subprocess.run(
            [str(cjpeg), "-lossless", "1", str(ppm)],
            capture_output=True,
            check=True,
            timeout=5,
        ).stdout
        source.write_bytes(encoded)
        for fastdct in (False, True):
            np.testing.assert_array_equal(djpeg_rgb(exe, source, fastdct), expected)
            for backend in ("auto", "turbojpeg"):
                check_entry_points(source, encoded, expected, backend, fastdct, "rgb")
        lossless = dict(
            jpeg_sha256=sha256(encoded),
            rgb_sha256=sha256(expected),
            bits=8,
            predictor=1,
            point_transform=0,
        )
    if not distinguishable:
        raise ValueError("native oracle produced no discriminating fixtures")
    return dict(
        djpeg=str(exe),
        djpeg_sha256=sha256(exe.read_bytes()),
        cjpeg=str(cjpeg),
        cjpeg_sha256=sha256(cjpeg.read_bytes()),
        lossless=lossless,
        distinguishable=distinguishable,
        samples=samples,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    modes = parser.add_subparsers(dest="action", required=True)
    reference = modes.add_parser("reference", help="hash RGB with the released wheel")
    corpus = modes.add_parser("corpus", help="compare the candidate to release hashes")
    corpus.add_argument("--release", type=Path, required=True)
    for mode in (reference, corpus):
        source = mode.add_mutually_exclusive_group(required=True)
        source.add_argument("--manifest", type=Path)
        source.add_argument("--store", type=Path)
    oracle = modes.add_parser("oracle")
    oracle.add_argument("--djpeg", type=Path, required=True)
    args = parser.parse_args()
    environment = native_identity()
    if environment["native_sha256"] != args.native_sha256:
        raise ValueError(f"wrong installed native module: {environment}")
    if "turbojpeg" not in imgread.supported_backends():
        raise ValueError("RGB checks require a native TurboJPEG build")
    if args.action != "reference":
        signature = inspect.signature(imgread.Loader)
        flag = signature.parameters.get("fastdct")
        if (
            flag is None
            or flag.kind != flag.KEYWORD_ONLY
            or flag.default is not False
            or "fastupsample" in signature.parameters
        ):
            raise ValueError(f"wrong public Loader signature: {signature}")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        action = {
            "reference": release_reference,
            "corpus": corpus_check,
            "oracle": oracle_check,
        }
        result = action[args.action](args)
    save_json(
        args.output,
        dict(schema_version=1, action=args.action, environment=environment, **result),
    )


if __name__ == "__main__":
    main()
