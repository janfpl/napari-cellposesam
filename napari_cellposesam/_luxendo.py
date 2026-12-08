"""Luxendo HDF5 (.lux.h5) reader.

Ported from the Luxendo support in shifter (``shifter/h5_utils.py`` and
``shifter/data_loader.py``). A Luxendo light-sheet acquisition stores one
channel per flat HDF5 file:

- ``Data``: the full-resolution volume, (Z, Y, X)
- ``Data_W_H_D``: optional resolution pyramid levels, downsampled W times in
  X, H times in Y and D times in Z
- ``metadata``: a JSON string; ``processingInformation`` holds the voxel size
  (``voxel_size_um``: width = X, height = Y, depth = Z) and the channel
  description

Volumes are opened lazily as dask arrays, as napari multiscale layers when the
file has pyramid levels, scaled in micrometres from the metadata. Drop a single
file, several files or a folder of them onto napari: each file opens as one
channel layer. ``main*`` header files and Imaris / BigDataViewer sidecars
(``*.ims``, ``*_bdv.h5``) in a folder are skipped.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Pyramid dataset names: Data_W_H_D (all integers).
_PYRAMID_RE = re.compile(r"^Data_(\d+)_(\d+)_(\d+)$")

# Colormaps for the channels of a multi-file read; a single file opens in gray.
_CHANNEL_COLORMAPS = ("green", "magenta", "cyan", "yellow", "red", "blue")

# h5py file handles must stay open while the dask arrays read from them, so
# they live here for the session (one handle per file, reused on reopening).
_open_files: dict[str, Any] = {}
_open_lock = threading.Lock()


def _open(path: Path | str):
    import h5py

    key = str(Path(path).resolve())
    with _open_lock:
        f = _open_files.get(key)
        if f is None or not f.id.valid:
            f = _open_files[key] = h5py.File(key, "r")
        return f


def close_all() -> None:
    """Close every file handle the reader opened (their layers stop reading)."""
    with _open_lock:
        for f in _open_files.values():
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass
        _open_files.clear()


def _is_h5_name(path: Path) -> bool:
    return path.name.lower().endswith(".h5")


def _is_sidecar(path: Path) -> bool:
    """main* header files and BigDataViewer headers: not channel data."""
    name = path.name.lower()
    return name.startswith("main") or name.endswith("_bdv.h5")


def is_luxendo_file(path: Path | str) -> bool:
    """A flat Luxendo HDF5 file: an .h5 file with a top-level ``Data`` dataset."""
    path = Path(path)
    if not (path.is_file() and _is_h5_name(path)) or _is_sidecar(path):
        return False
    try:
        import h5py

        with h5py.File(str(path), "r") as f:
            return isinstance(f.get("Data", getlink=False), h5py.Dataset)
    except Exception:  # noqa: BLE001
        return False


def scan_h5_files(directory: Path | str) -> list[Path]:
    """Sorted Luxendo channel files in *directory* (headers and sidecars skipped)."""
    directory = Path(directory)
    return sorted(p for p in directory.iterdir() if is_luxendo_file(p))


def parse_h5_metadata(h5file: Any) -> dict[str, Any]:
    """Parse the ``metadata`` dataset of an open Luxendo file.

    Returns an empty dict when it is missing or unparseable. Keys that may be
    present: ``voxel_size_um`` ((z, y, x) floats), ``image_size_vx``,
    ``channel_description``, ``channel_id``, ``raw_metadata``.
    """
    result: dict[str, Any] = {}
    if "metadata" not in h5file:
        return result
    try:
        raw = h5file["metadata"][()]
        if isinstance(raw, np.ndarray):  # stored as a 1-element array of strings
            raw = raw.ravel()[0]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        meta = json.loads(raw)
        result["raw_metadata"] = meta
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to parse Luxendo H5 metadata: %s", exc)
        return result

    proc = meta.get("processingInformation", {}) if isinstance(meta, dict) else {}

    voxel = proc.get("voxel_size_um", {})
    if isinstance(voxel, dict):
        try:
            x = float(voxel.get("width", 0))
            y = float(voxel.get("height", x) or x)
            z = float(voxel.get("depth", 0))
            if x > 0 and y > 0 and z > 0:
                result["voxel_size_um"] = (z, y, x)
        except (TypeError, ValueError):
            pass

    img_size = proc.get("image_size_vx", {})
    if isinstance(img_size, dict):
        result["image_size_vx"] = img_size
    if proc.get("channel_description"):
        result["channel_description"] = str(proc["channel_description"])
    if proc.get("channel_id", "") != "":
        result["channel_id"] = proc["channel_id"]
    return result


def detect_pyramid_levels(h5file: Any) -> list[tuple[str, int, int, int]]:
    """``(name, factor_w, factor_h, factor_d)`` of each pyramid level, finest first.

    ``Data`` (full resolution) is not included.
    """
    levels = []
    for name in h5file.keys():
        m = _PYRAMID_RE.match(name)
        if m:
            levels.append((name, int(m.group(1)), int(m.group(2)), int(m.group(3))))
    levels.sort(key=lambda t: t[1] * t[2] * t[3])
    return levels


def _channel_name(path: Path, meta: dict[str, Any]) -> str:
    stem = path.name
    for suffix in (".lux.h5", ".h5"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    desc = meta.get("channel_description")
    return f"{stem} [{desc}]" if desc and desc not in stem else stem


def _dask_from_dataset(ds):
    import dask.array as da

    # whole planes per chunk, as many planes as the file stores together, so a
    # displayed slice decompresses each HDF5 chunk it touches once
    if ds.ndim == 3:
        cz = ds.chunks[0] if ds.chunks else 64
        chunks = (max(1, min(cz, ds.shape[0])), -1, -1)
    else:
        chunks = tuple(-1 for _ in ds.shape)
    return da.from_array(ds, chunks=chunks)


def _valid_pyramid(full_shape, levels) -> list:
    """Keep levels that shrink monotonically, as napari multiscale requires."""
    kept, prev = [], full_shape
    for name, arr in levels:
        if arr.ndim == len(prev) and all(s <= p for s, p in zip(arr.shape, prev)) and arr.shape != prev:
            kept.append(arr)
            prev = arr.shape
        else:
            logger.info("Skipping pyramid level %s with shape %s", name, arr.shape)
    return kept


def read_lux_h5(path: Path | str, colormap: str = "gray") -> tuple:
    """Open one Luxendo file as a napari image LayerData tuple (lazy)."""
    path = Path(path)
    f = _open(path)
    if "Data" not in f:
        raise ValueError(f"{path.name}: not a flat Luxendo H5 file (missing 'Data' dataset).")

    full = _dask_from_dataset(f["Data"])
    levels = []
    for name, *_ in detect_pyramid_levels(f):
        try:
            levels.append((name, _dask_from_dataset(f[name])))
        except Exception as exc:  # noqa: BLE001  (e.g. a dangling external link)
            logger.info("Skipping pyramid level %s: %s", name, exc)
    pyramid = _valid_pyramid(full.shape, levels)

    meta = parse_h5_metadata(f)
    kwargs: dict[str, Any] = {
        "name": _channel_name(path, meta),
        "colormap": colormap,
        "blending": "additive" if colormap != "gray" else "translucent",
        "metadata": {"luxendo": {k: v for k, v in meta.items() if k != "raw_metadata"},
                     "luxendo_metadata": meta.get("raw_metadata", {}),
                     "luxendo_path": str(path)},
    }
    if full.ndim == 3:
        kwargs["axis_labels"] = ("z", "y", "x")
    elif full.ndim == 2:
        kwargs["axis_labels"] = ("y", "x")
    voxel = meta.get("voxel_size_um")
    if voxel:
        kwargs["scale"] = voxel[-full.ndim:]
        kwargs["units"] = ("µm",) * full.ndim

    if pyramid:
        data = [full, *pyramid]
        kwargs["multiscale"] = True
    else:
        data = full
    return data, kwargs, "image"


def _collect(path) -> list[Path] | None:
    """The Luxendo files a path (or list of paths) names, None if it names none."""
    paths = list(path) if isinstance(path, (list, tuple)) else [path]
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found = scan_h5_files(p)
            if not found:
                return None
            files.extend(found)
        elif is_luxendo_file(p):
            files.append(p)
        else:
            return None
    return files or None


def get_reader(path):
    """napari reader hook: .lux.h5 files, or a folder of them (one layer per channel)."""
    files = _collect(path)
    if files is None:
        return None

    def reader(p):
        found = _collect(p) or []
        many = len(found) > 1
        return [read_lux_h5(f, _CHANNEL_COLORMAPS[i % len(_CHANNEL_COLORMAPS)] if many else "gray")
                for i, f in enumerate(found)]

    return reader


def add_layers(viewer, files) -> list:
    """Add Luxendo files to *viewer*, one layer per channel, each recording its own file
    as its source (so saved sessions reopen exactly that channel)."""
    from napari.layers import Layer

    try:
        from napari.layers._source import layer_source
    except ImportError:  # private napari API: without it the layers just have no source
        from contextlib import nullcontext

        def layer_source(**_):
            return nullcontext()

    many = len(files) > 1
    added = []
    for i, f in enumerate(files):
        cmap = _CHANNEL_COLORMAPS[i % len(_CHANNEL_COLORMAPS)] if many else "gray"
        data, kwargs, ltype = read_lux_h5(f, cmap)
        with layer_source(path=str(f), reader_plugin="napari-cellposesam"):
            added.append(viewer.add_layer(Layer.create(data, kwargs, ltype)))
    return added


def add_open_buttons(mgui, viewer=None):
    """Put 'open Luxendo file(s) / folder' buttons at the top of the cellpose widget.

    They open through this reader directly, so napari's builtin reader (which
    also claims .h5 files and folders) is never asked.
    """
    from qtpy.QtWidgets import QFileDialog, QHBoxLayout, QPushButton, QWidget

    def _viewer():
        if viewer is not None:
            return viewer
        try:
            return mgui.viewer.value
        except Exception:  # noqa: BLE001
            import napari

            return napari.current_viewer()

    def _open(paths):
        files = _collect(paths) if paths else None
        if not files:
            if paths:
                from napari.utils.notifications import show_warning

                show_warning(f"no Luxendo .lux.h5 files (with a 'Data' dataset) in {', '.join(map(str, paths))}")
            return
        try:
            add_layers(_viewer(), files)
        except Exception as exc:  # noqa: BLE001
            from napari.utils.notifications import show_error

            show_error(f"could not open Luxendo data: {exc}")

    row = QWidget()
    row.setObjectName("luxendo_open_row")
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    files_btn = QPushButton("open .lux.h5 file(s)…")
    files_btn.setToolTip("open Luxendo .lux.h5 channel files as lazy (multiscale) image layers, "
                         "scaled in µm from their metadata")
    folder_btn = QPushButton("open .lux.h5 folder…")
    folder_btn.setToolTip("open every Luxendo channel file in a folder, one layer per channel "
                          "(main* headers and Imaris / BigDataViewer sidecars are skipped)")
    files_btn.clicked.connect(lambda: _open(QFileDialog.getOpenFileNames(
        row, "Open Luxendo .lux.h5 files", "", "Luxendo HDF5 (*.lux.h5 *.h5);;All files (*)")[0]))

    def _open_folder():
        d = QFileDialog.getExistingDirectory(row, "Open a folder of Luxendo .lux.h5 files")
        _open([d] if d else [])

    folder_btn.clicked.connect(_open_folder)
    layout.addWidget(files_btn)
    layout.addWidget(folder_btn)
    mgui.native.layout().insertWidget(0, row)
    mgui._luxendo_row = row
    return row
