"""Verify build identity, workers and delivery before aggregating paired timings."""

import hashlib
import json
import math
import platform
import sys
import zipfile
from importlib import metadata
from pathlib import Path
from statistics import median

from imgread_benchmark.dataloader.models import FASTDCT_READERS, digest

SELECTION = "597e599724dc26121fdfca6aedb9d14b964b8a034213852136d1c292307d8766"
MANIFEST_SHA = "c32d3072fdcf0f2689aeab141291fd807bb03f180df1b9c9f3b5e42384d3a6c2"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(wheel):
    import imgread._native

    native = Path(imgread._native.__file__).resolve()
    prefix = Path(sys.prefix).resolve()
    require(native.is_relative_to(prefix), f"{native} is outside {prefix}")
    with zipfile.ZipFile(wheel) as package:
        (name,) = [
            n
            for n in package.namelist()
            if n.startswith("imgread/_native.") and n.endswith(".so")
        ]
        wheel_native_sha = hashlib.sha256(package.read(name)).hexdigest()
    require(sha(native) == wheel_native_sha, f"{native} does not match {wheel}")
    deps = {
        dist.metadata["Name"]: dist.version
        for dist in metadata.distributions()
        if dist.metadata["Name"].lower() != "imgread"
    }
    return dict(
        wheel=str(Path(wheel).resolve()),
        wheel_sha256=sha(wheel),
        native=str(native),
        native_sha256=wheel_native_sha,
        environment=str(prefix),
        dependencies=deps,
        python=platform.python_version(),
        host=platform.node(),
    )


def verify(cell, reader, build, manifest, epochs, batch):
    cell = Path(cell)
    sample = read(cell / "result/result.json")
    info = read(build)
    require(
        sample["status"] == "success"
        and not sample["warnings"]
        and sample["error"] is None,
        f"{cell}: run failed or reported warnings",
    )
    require(
        sample["reader"]["id"] == reader and sample["reader"]["available"],
        f"{cell}: expected available reader {reader}, recorded {sample['reader']}",
    )
    require(sample["manifest"] == manifest, f"{cell}: unexpected manifest")
    count = manifest["selected_n"]
    require(len(manifest["entries"]) == count, f"{cell}: manifest count mismatch")
    config = sample["config"]["effective"]
    expected = dict(
        reader=reader,
        batch_size=batch,
        epochs=epochs,
        geometry=True,
        storage="memory",
        num_workers=2,
        persistent_workers=True,
        pin_memory=False,
        prefetch_factor=2,
        shuffle=False,
        seed=0,
        drop_last=False,
        monitor_resources=False,
    )
    for key, value in expected.items():
        require(
            config[key] == value,
            f"{cell}: expected {key}={value!r}, got {config[key]!r}",
        )
    require(sample["environment"]["start_method"] == "spawn", f"{cell}: expected spawn")
    require(
        sample["environment"]["threads"]["torch_intra"]
        == sample["environment"]["threads"]["torch_interop"]
        == 1,
        f"{cell}: expected one intra-op and one inter-op thread",
    )
    require(
        sample["delivery_summary"]["status"] == "complete"
        and sample["delivery_summary"]["unconfirmed_deliveries"] == 0,
        f"{cell}: incomplete or unconfirmed delivery",
    )
    require(len(sample["epochs"]) == epochs, f"{cell}: expected {epochs} epochs")
    order_id = digest(list(range(count)))
    for index, epoch in enumerate(sample["epochs"]):
        location = f"{cell}, epoch {index}"
        require(
            epoch["status"] == "success" and epoch["index"] == index,
            f"{location}: failed or out of order",
        )
        require(
            epoch["images_delivered"] == count and epoch["images_dropped"] == 0,
            f"{location}: incorrect image delivery count",
        )
        require(
            epoch["batches_delivered"] == math.ceil(count / batch),
            f"{location}: incorrect batch count",
        )
        require(
            epoch["delivered_order_id"] == epoch["order_id"] == order_id,
            f"{location}: unexpected order",
        )
    workers = [read(path) for path in sorted((cell / "workers").glob("*.json"))]
    require(
        [w["worker_id"] for w in workers] == [0, 1], f"{cell}: expected workers 0 and 1"
    )
    require(
        len({w["pid"] for w in workers}) == 2, f"{cell}: expected distinct worker PIDs"
    )
    for worker in workers:
        location = f"{cell}, worker {worker['worker_id']}"
        require(
            worker["reader"] == reader and worker["backend"] == "turbojpeg",
            f"{location}: unexpected reader or backend",
        )
        mode = FASTDCT_READERS[reader]
        require(
            worker["fastdct_argument"] is mode
            and worker["fastdct_enabled"] is bool(mode),
            f"{location}: unexpected fastdct setting",
        )
        require(
            worker["path"] == info["native"]
            and worker["sha256"] == info["native_sha256"],
            f"{location}: native module does not match {build}",
        )
        require(
            worker["pythonwarnings"] == "error::RuntimeWarning",
            f"{location}: unexpected warning policy",
        )
    times = [e["epoch_seconds"] for e in sample["epochs"]]
    late = median(times[1:])
    require(
        math.isclose(late, sample["late_epoch_seconds_median"], rel_tol=1e-12),
        f"{cell}: incorrect late-epoch median",
    )
    return dict(
        cell=cell.name,
        reader=reader,
        execution_id=sample["execution_id"],
        first_epoch_seconds=times[0],
        late_median_seconds=late,
        images_per_second=count / late,
        worker_pids=[w["pid"] for w in workers],
    )


def snapshot(directory):
    from imgread_benchmark.dataloader.manifest import snapshot_files

    files = sorted(
        path
        for path in Path(directory).rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg"}
    )
    return snapshot_files(files).to_dict()


def check_manifest(path, manifest):
    require(
        manifest["selected_n"] == len(manifest["entries"]) == 3925,
        f"{path}: expected 3925 entries",
    )
    if sha(path) == MANIFEST_SHA and manifest["selection_id"] == SELECTION:
        return
    # Absolute paths and file stats change when the same corpus is extracted elsewhere.
    # Bind relocated manifests to the original order, geometry and every JPEG byte.
    encoded = hashlib.sha256()
    for entry in manifest["entries"]:
        shape = [entry["header"]["height"], entry["header"]["width"], 3]
        encoded.update(json.dumps(shape).encode())
        with Path(entry["path"]).open("rb") as stream:
            encoded.update(hashlib.file_digest(stream, "sha256").digest())
    require(
        encoded.hexdigest()
        == "302e1e9009d017aa56d2c2f9ccb64086603a79545403d3abff82b2f5d1504a8c",
        f"{path}: unexpected ordered input corpus",
    )


def _summarize_block(directory, modes, order, manifest, execution_ids):
    cells = []
    for pos, letter in enumerate(order):
        env, reader = modes[letter == "B"]
        source = directory / f"{order}-{pos}-{letter}"
        cell = verify(
            source, reader, directory.parent / f"{env}-identity.json", manifest, 5, 16
        )
        execution_id = cell["execution_id"]
        require(
            isinstance(execution_id, str) and execution_id.strip(),
            f"{source}: missing execution ID",
        )
        require(
            execution_id not in execution_ids,
            f"{source}: duplicate execution {execution_id}",
        )
        execution_ids.add(execution_id)
        cells.append(cell)
    changes = []
    for i in (0, 2):
        rates = {
            letter: c["images_per_second"]
            for letter, c in zip(order[i : i + 2], cells[i : i + 2], strict=True)
        }
        changes.append(100 * (rates["B"] / rates["A"] - 1))
    return dict(
        order=order,
        cells=cells,
        paired_percent=changes,
        median_paired_percent=median(changes),
    )


def summarize(directory, manifest_path, repeat_comparison=None, repeat_order=None):
    root = Path(directory)
    manifest = read(manifest_path)
    check_manifest(manifest_path, manifest)
    pairs = {
        "release-default": (
            ("control", "imgread-turbo-default"),
            ("candidate", "imgread-turbo-fastdct-off"),
        ),
        "default-fastdct": (
            ("candidate", "imgread-turbo-fastdct-off"),
            ("candidate", "imgread-turbo-fastdct-on"),
        ),
    }
    orders = ("ABBA", "BAAB")
    if repeat_comparison is not None:
        if repeat_comparison not in pairs:
            raise ValueError(f"unknown comparison {repeat_comparison}")
        if repeat_order not in orders:
            raise ValueError(f"unknown block order {repeat_order}")

    # Verify all primary cells before accepting a diagnostic repeat in this run.
    execution_ids = set()
    primary = {}
    for name, modes in pairs.items():
        primary[name] = [
            _summarize_block(root / name, modes, order, manifest, execution_ids)
            for order in orders
        ]
    if repeat_comparison is None:
        return primary
    repeat = _summarize_block(
        root / f"repeat-{repeat_comparison}",
        pairs[repeat_comparison],
        repeat_order,
        manifest,
        execution_ids,
    )
    return {repeat_comparison: [repeat]}


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "manifest":
        answer = snapshot(*args)
    elif cmd == "check":
        cell, reader, build, manifest, epochs, batch = args
        answer = verify(cell, reader, build, read(manifest), int(epochs), int(batch))
    elif cmd == "identity":
        answer = identity(*args)
    elif cmd == "summarize":
        answer = summarize(*args)
    else:
        raise SystemExit(f"unknown operation: {cmd}")
    print(json.dumps(answer, indent=2))
