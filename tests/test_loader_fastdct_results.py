import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scripts import loader_fastdct_results as results


def test_optimized_identity_rejects_wrong_wheel(tmp_path):
    native = Path(pytest.importorskip("imgread._native").__file__).resolve()
    if not native.is_relative_to(Path(sys.prefix).resolve()):
        pytest.skip("identity requires imgread installed in this environment")
    wheel = tmp_path / "wrong.whl"
    with zipfile.ZipFile(wheel, "w") as package:
        package.writestr("imgread/" + native.name, b"a different native module")

    script = Path(__file__).resolve().parents[1] / "scripts/loader_fastdct_results.py"
    result = subprocess.run(
        [sys.executable, script, "identity", wheel],
        env={**os.environ, "PYTHONOPTIMIZE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert f"does not match {wheel}" in result.stderr


@pytest.mark.parametrize(
    "invalid_repeat, message",
    [
        ("primary block", "duplicate execution"),
        ("other comparison", "duplicate execution"),
        ("same repeat", "duplicate execution"),
        ("empty ID", "missing execution ID"),
    ],
)
def test_repeat_requires_four_new_executions(
    tmp_path, monkeypatch, invalid_repeat, message
):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "selection_id": results.SELECTION,
                "selected_n": 3925,
                "entries": [{}] * 3925,
            }
        )
    )
    monkeypatch.setattr(results, "MANIFEST_SHA", results.sha(manifest))

    # Supply the two verified cell fields needed for aggregation.
    def verified_cell(path, *args):
        return {"execution_id": path.read_text(), "images_per_second": 1}

    monkeypatch.setattr(results, "verify", verified_cell)
    for comparison in ("release-default", "default-fastdct"):
        primary = tmp_path / comparison
        primary.mkdir()
        for order in ("ABBA", "BAAB"):
            for pos, letter in enumerate(order):
                cell = primary / f"{order}-{pos}-{letter}"
                cell.write_text(str(cell.relative_to(tmp_path)))

    repeat = tmp_path / "repeat-release-default"
    if invalid_repeat == "primary block":
        shutil.copytree(tmp_path / "release-default", repeat)
    else:
        repeat.mkdir()
        for pos, letter in enumerate("BAAB"):
            (repeat / f"BAAB-{pos}-{letter}").write_text(f"repeat-{pos}")
        first = repeat / "BAAB-0-B"
        if invalid_repeat == "other comparison":
            shutil.copyfile(tmp_path / "default-fastdct" / "ABBA-0-A", first)
        elif invalid_repeat == "same repeat":
            shutil.copyfile(repeat / "BAAB-3-B", first)
        else:
            first.write_text("")

    with pytest.raises(ValueError, match=message):
        results.summarize(tmp_path, manifest, "release-default", "BAAB")
