import pytest

from imgread_benchmark.dataloader.models import FASTDCT_READERS
from imgread_benchmark.dataloader.readers import check_runtime, get_reader


@pytest.mark.parametrize("reader_id, mode", FASTDCT_READERS.items())
@pytest.mark.parametrize("storage", ("files", "memory"))
def test_public_fastdct_reader(monkeypatch, reader_id, mode, storage):
    imgread = pytest.importorskip("imgread")
    monkeypatch.setattr(imgread, "supported_backends", lambda: ("image", "turbojpeg"))

    class Loader:
        def __init__(self, **kwargs):
            self.options = kwargs

        def decode(self, data):
            return ("memory", self.options)

        def __call__(self, path):
            return ("files", self.options)

    monkeypatch.setattr(imgread, "Loader", Loader)
    options = dict(color="rgb", dtype="uint8", backend="turbojpeg", limits="safe")
    if mode is not None:
        options["fastdct"] = mode
    assert get_reader(reader_id, storage)(b"input") == (storage, options)


@pytest.mark.parametrize("reader_id", FASTDCT_READERS)
@pytest.mark.parametrize("storage", ("files", "memory"))
def test_public_fastdct_requires_turbojpeg(monkeypatch, reader_id, storage):
    pytest.importorskip("torchvision")
    imgread = pytest.importorskip("imgread")
    monkeypatch.setattr(imgread, "supported_backends", lambda: ("image",))
    monkeypatch.setattr(imgread, "Loader", lambda **kwargs: pytest.fail("fallback"))
    with pytest.raises(ValueError, match="turbojpeg"):
        check_runtime(reader_id, storage)


@pytest.mark.parametrize("reader_id, mode", FASTDCT_READERS.items())
@pytest.mark.parametrize("storage", ("files", "memory"))
def test_public_fastdct_on_legacy_native_loader(monkeypatch, reader_id, mode, storage):
    pytest.importorskip("torchvision")
    imgread = pytest.importorskip("imgread")
    monkeypatch.setattr(imgread, "supported_backends", lambda: ("image", "turbojpeg"))

    class LegacyLoader:
        def __init__(self, *, color, dtype, backend, limits):
            pass

        def decode(self, data):
            return "memory"

        def __call__(self, path):
            return "files"

    monkeypatch.setattr(imgread, "Loader", LegacyLoader)
    if mode is None:
        assert check_runtime(reader_id, storage).available
        assert get_reader(reader_id, storage)(b"input") == storage
    else:
        with pytest.raises(ValueError, match="fastdct"):
            check_runtime(reader_id, storage)
