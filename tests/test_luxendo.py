"""Luxendo .lux.h5 reader, on synthetic files laid out like shifter's test data."""
import json

import h5py
import numpy as np
import pytest

from napari_cellposesam import _luxendo

SHAPE = (8, 32, 48)  # (Z, Y, X)
VOXEL_XY, VOXEL_Z = 0.40625, 2.0


def _write(path, desc, pyramids=True, value=0):
    nz, ny, nx = SHAPE
    meta = {"processingInformation": {
        "voxel_size_um": {"width": VOXEL_XY, "height": VOXEL_XY, "depth": VOXEL_Z},
        "image_size_vx": {"width": nx, "height": ny, "depth": nz},
        "channel_description": desc,
        "channel_id": 0,
    }}
    data = (np.arange(np.prod(SHAPE), dtype=np.uint16).reshape(SHAPE) + value)
    with h5py.File(path, "w") as f:
        f.create_dataset("Data", data=data, chunks=(4, 16, 16))
        if pyramids:
            f.create_dataset("Data_2_2_1", data=data[:, ::2, ::2])
            f.create_dataset("Data_4_4_2", data=data[::2, ::4, ::4])
        f.create_dataset("metadata", data=json.dumps(meta))
    return data


@pytest.fixture(autouse=True)
def _close_files():
    yield
    _luxendo.close_all()


def test_metadata_and_pyramids(tmp_path):
    _write(tmp_path / "ch0.lux.h5", "Green-488")
    with h5py.File(tmp_path / "ch0.lux.h5", "r") as f:
        meta = _luxendo.parse_h5_metadata(f)
        assert meta["voxel_size_um"] == (VOXEL_Z, VOXEL_XY, VOXEL_XY)
        assert meta["channel_description"] == "Green-488"
        assert [lv[0] for lv in _luxendo.detect_pyramid_levels(f)] == ["Data_2_2_1", "Data_4_4_2"]


def test_read_single_file_multiscale(tmp_path):
    path = tmp_path / "stack_ch0.lux.h5"
    data = _write(path, "Green-488")
    reader = _luxendo.get_reader(str(path))
    assert reader is not None
    [(layer_data, kwargs, ltype)] = reader(str(path))
    assert ltype == "image"
    assert kwargs["multiscale"] is True
    assert [d.shape for d in layer_data] == [SHAPE, (8, 16, 24), (4, 8, 12)]
    np.testing.assert_array_equal(np.asarray(layer_data[0]), data)
    assert tuple(kwargs["scale"]) == (VOXEL_Z, VOXEL_XY, VOXEL_XY)
    assert kwargs["axis_labels"] == ("z", "y", "x")
    assert kwargs["name"] == "stack_ch0 [Green-488]"


def test_read_without_pyramids_is_lazy(tmp_path):
    path = tmp_path / "a.lux.h5"
    data = _write(path, "Red-561", pyramids=False)
    [(layer_data, kwargs, _)] = _luxendo.get_reader(str(path))(str(path))
    assert "multiscale" not in kwargs
    assert type(layer_data).__module__.startswith("dask")
    np.testing.assert_array_equal(np.asarray(layer_data[3]), data[3])


def test_read_folder_skips_headers(tmp_path):
    _write(tmp_path / "ch0.lux.h5", "Green-488")
    _write(tmp_path / "ch1.lux.h5", "Red-561", value=7)
    _write(tmp_path / "main_header.h5", "x")
    with h5py.File(tmp_path / "stack_bdv.h5", "w") as f:
        f.create_group("t00000")
    (tmp_path / "notes.txt").write_text("hi")
    layers = _luxendo.get_reader(str(tmp_path))(str(tmp_path))
    assert [kw["name"] for _, kw, _ in layers] == ["ch0 [Green-488]", "ch1 [Red-561]"]
    assert [kw["colormap"] for _, kw, _ in layers] == ["green", "magenta"]


def test_rejects_other_files(tmp_path):
    with h5py.File(tmp_path / "other.h5", "w") as f:
        f.create_dataset("images", data=np.zeros((2, 2)))
    assert _luxendo.get_reader(str(tmp_path / "other.h5")) is None
    assert _luxendo.get_reader(str(tmp_path)) is None
    (tmp_path / "x.tif").write_bytes(b"")
    assert _luxendo.get_reader(str(tmp_path / "x.tif")) is None


def test_manifest_registers_reader():
    import npe2
    from pathlib import Path

    import napari_cellposesam

    pm = npe2.PluginManifest.from_file(Path(napari_cellposesam.__file__).parent / "napari.yaml")
    readers = {r.command: r for r in pm.contributions.readers}
    assert "*.h5" in readers["napari-cellposesam.read_luxendo"].filename_patterns
