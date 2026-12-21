"""Synthetic data for the tests of the model-evaluation helpers in scripts/ (eval_blocks.py,
score_blocks.py, run_musam2_blocks.py): a small Luxendo-style .lux.h5 with tissue, nuclei at known
places and a resolution pyramid, and label blocks with known errors."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

VOXEL_UM = (1.0, 0.5, 0.5)  # z, y, x
OFFSET, TISSUE, NUCLEUS = 113, 460, 2100


def paint(arr: np.ndarray, center, radii, value) -> np.ndarray:
    """Set an ellipsoid to value; returns its mask (full array shape)."""
    lo = [max(0, int(np.floor(c - r))) for c, r in zip(center, radii)]
    hi = [min(n, int(np.ceil(c + r)) + 1) for c, r, n in zip(center, radii, arr.shape)]
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    grids = np.ogrid[box]
    m = sum(((g - c) / r) ** 2 for g, c, r in zip(grids, center, radii)) <= 1.0
    arr[box][m] = value
    full = np.zeros(arr.shape, bool)
    full[box] = m
    return full


def pyramid(data: np.ndarray, f) -> np.ndarray:
    fz, fy, fx = f
    z, y, x = (s // k for s, k in zip(data.shape, f))
    return data[: z * fz, : y * fy, : x * fx].reshape(z, fz, y, fy, x, fx).mean(axis=(1, 3, 5)).astype(np.uint16)


def nucleus_centers(shape):
    """Dense nuclei where y < 96, three in a sparse corner (y >= 96, x < 64), none in the rest of the
    tissue (y >= 96, 64 <= x < 160); x >= 160 is outside the tissue."""
    centers = [(z, y, x) for z in range(6, shape[0] - 8, 12) for y in range(10, 90, 16) for x in range(10, 150, 16)]
    centers += [(z, 124, 30) for z in (10, 40, 70)]
    return centers


def make_lux_h5(path: Path, shape=(96, 192, 192), seed=0, shift_l2=None):
    """A .lux.h5 with Data, Data_2_2_2, Data_4_4_4 and Data_2_2_1 (Luxendo's Data_W_H_D: 2x in x and y,
    every plane). shift_l2 rolls Data_2_2_2 by that many voxels (z, y, x), to test the alignment check."""
    import h5py

    rng = np.random.default_rng(seed)
    vol = np.full(shape, OFFSET, np.float32)
    vol[:, :, :160] = TISSUE
    labels = np.zeros(shape, np.uint16)
    for k, c in enumerate(nucleus_centers(shape), 1):
        m = paint(vol, c, (3, 5, 5), NUCLEUS)
        labels[m] = k
    vol += rng.normal(0, 20, shape).astype(np.float32)
    data = np.clip(vol, 0, 65535).astype(np.uint16)
    l2 = pyramid(data, (2, 2, 2))
    if shift_l2 is not None:
        l2 = np.roll(l2, shift_l2, axis=(0, 1, 2))
    meta = {"processingInformation": {"voxel_size_um": {"width": VOXEL_UM[2], "height": VOXEL_UM[1],
                                                        "depth": VOXEL_UM[0]}}}
    with h5py.File(path, "w") as f:
        f.create_dataset("Data", data=data, chunks=(8, 64, 64))
        f["Data"].attrs["element_size_um"] = VOXEL_UM
        f.create_dataset("Data_2_2_2", data=l2)
        f.create_dataset("Data_4_4_4", data=pyramid(data, (4, 4, 4)))
        f.create_dataset("Data_2_2_1", data=pyramid(data, (1, 2, 2)))
        f.create_dataset("metadata", data=json.dumps(meta))
    return data, labels


def write_points(path: Path, pts) -> None:
    """A napari Points CSV (File > Save Selected Layers)."""
    lines = ["index,axis-0,axis-1,axis-2"] + [f"{i},{p[0]},{p[1]},{p[2]}" for i, p in enumerate(pts)]
    Path(path).write_text("\n".join(lines) + "\n")


def block_case(shape=(32, 96, 96)):
    """Ground truth, a prediction with known errors, the raw block and the census of one block.

    GT: A, B, C, D, E, F scored; G uncertain; T too small. Prediction: A exact; B shifted 2 px in x
    (IoU between 0.5 and 0.75); C missing; D split in a larger and a smaller piece; E and F merged into
    one object; G found (ignored); H a false positive; a speck under the minimum size.
    """
    gt = np.zeros(shape, np.uint16)
    pred = np.zeros(shape, np.uint16)
    raw = np.full(shape, TISSUE, np.uint16)
    centers = {"A": (10, 16, 16), "B": (10, 16, 48), "C": (10, 48, 16), "D": (10, 48, 48),
               "E": (22, 16, 16), "F": (22, 16, 36), "G": (22, 48, 48)}
    radii = {k: (4, 8, 8) for k in centers}
    radii["F"] = (4, 6, 6)
    masks = {}
    for i, (k, c) in enumerate(centers.items(), 1):
        masks[k] = paint(gt, c, radii[k], i)
        raw[masks[k]] = 600 if k == "C" else NUCLEUS  # C is dim
    gt[1:3, 88:91, 1:4] = 20  # T: 18 voxels = 4.5 um3, under the 10 um3 minimum
    # prediction
    pred[masks["A"]] = 1
    pred[np.roll(masks["B"], 2, axis=2)] = 2
    d = masks["D"]
    xx = np.arange(shape[2])[None, None, :]
    pred[d & (xx < 50)] = 4
    pred[d & (xx >= 50)] = 5
    ef = masks["E"] | masks["F"]
    ef[21:24, 14:18, 22:32] = True  # a bridge between them
    pred[ef] = 6
    pred[masks["G"]] = 7
    paint(pred, (22, 80, 80), (4, 8, 8), 8)  # H
    pred[2, 2, 80:84] = 9  # speck, 4 voxels
    census = [centers[k] for k in "ABCDEF"] + [(2, 90, 2)]
    uncertain = [centers["G"]]
    return {"gt": gt, "pred": pred, "raw": raw, "census": census, "uncertain": uncertain, "masks": masks,
            "centers": centers}


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / (a | b).sum())
