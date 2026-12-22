#!/usr/bin/env python3
"""
score_blocks.py - score 3D segmentations of test blocks against ground truth.

Step 8 of docs/EDU_MODEL_EVALUATION_PROTOCOL.md. Every --pred folder is one configuration: a label TIFF
per block (<id>_masks.tif from cellpose_pipeline.py segment or run_musam2_blocks.py, <id>.tif from
micro_sam's command line), at any level, with or without the margin eval_blocks.py cut. For each block:

  1. the prediction is cropped to the block (the sidecars in --images say where) and a coarser level is
     brought onto the L0 grid by nearest neighbour;
  2. objects under --min-volume-um3 are dropped from ground truth and prediction alike; ground-truth
     objects holding an `uncertain` point are ignored, and so is any predicted object lying more than
     half inside one;
  3. both are relabelled and matched with Cellpose's rule (cellpose.metrics._true_positive: Hungarian
     assignment on IoU; a pair counts if IoU >= threshold), reimplemented here so torch is not needed;
  4. F1, precision, recall and AP (Cellpose's TP / (TP + FP + FN)) at each IoU threshold, mSA, count
     error, splits and merges, false positives per mm3, volume and z-extent ratios of matched pairs,
     recall by contrast, F1 of centroids within --centroid-um, and GPU cost from segment_log.csv.

Totals are pooled over blocks; 95% intervals come from resampling blocks within their strata, and
configurations are compared with --reference on the same resamples (paired differences). It also checks
the census: each ground-truth mask should hold exactly one point (census or uncertain), and every point
should lie in a mask. Errors are written as napari points files, one per block and configuration.

Example:
  python scripts/score_blocks.py --gt edu_eval/gt_v1 --blocks edu_eval/blocks.csv --images edu_eval/images \\
      --pred edu_eval/preds/CP1/L0 edu_eval/preds/CP1/L2 edu_eval/preds/MS1/L0 --reference CP1/L0 \\
      --background-offset 113 --out edu_eval/scores/round1
Self-agreement: --pred self=edu_eval/gt_repeat (the blind repeat, scored like any configuration).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import platform
import re
from pathlib import Path

import numpy as np

log = logging.getLogger("score_blocks")

MSA_THRESHOLDS = tuple(round(0.5 + 0.05 * k, 2) for k in range(10))  # 0.50 ... 0.95, as in the muSAM papers
CI_METRICS = ("f1", "precision", "recall", "ap")  # per IoU threshold, with intervals


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def tkey(th: float) -> str:
    return f"{int(round(th * 100)):02d}"


def safe_div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)
    return out if out.ndim else float(out)


def nanmean(values) -> float:
    v = np.asarray(values, float)
    return float(v[np.isfinite(v)].mean()) if np.any(np.isfinite(v)) else float("nan")


def rnd(v, k=4):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else round(float(v), k)
    if isinstance(v, np.integer):
        return int(v)
    return v


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields and not k.startswith("_"):
                    fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: rnd(r.get(k)) for k in fields})


def read_tif(path: Path) -> np.ndarray:
    import tifffile

    return np.asarray(tifffile.imread(path))


def find_file(folder: Path, bid: str, suffixes=("_masks.tif", "_masks.tiff", ".tif", ".tiff")) -> Path | None:
    for s in suffixes:
        p = folder / f"{bid}{s}"
        if p.exists():
            return p
    return None


# --------------------------------------------------------------------------------------
# labels and matching
# --------------------------------------------------------------------------------------
def relabel(lab: np.ndarray):
    """Sequential labels 1..n (uint32), and the original id of each new label (ids[k - 1] for label k)."""
    lab = np.asarray(lab)
    if lab.dtype == bool:
        lab = lab.astype(np.uint8)
    if lab.size == 0:
        return lab.astype(np.uint32), np.zeros(0, np.int64)
    if np.issubdtype(lab.dtype, np.signedinteger) and lab.min() < 0:
        raise ValueError("labels must not be negative")
    if not np.issubdtype(lab.dtype, np.integer):
        if np.any(lab != np.round(lab)):
            raise ValueError("labels must be whole numbers")
        lab = lab.astype(np.int64)
    mx = int(lab.max())
    if mx < 2 ** 24:
        present = np.bincount(lab.ravel(), minlength=mx + 1) > 0
        present[0] = False
        ids = np.flatnonzero(present)
        lut = np.zeros(mx + 1, np.uint32)
        lut[ids] = np.arange(1, len(ids) + 1, dtype=np.uint32)
        return lut[lab], ids
    ids, inv = np.unique(lab, return_inverse=True)
    inv = inv.reshape(lab.shape).astype(np.uint32)
    if ids[0] == 0:
        return inv, ids[1:]
    return inv + 1, ids


def overlap_matrix(gt: np.ndarray, pred: np.ndarray, n_gt: int, n_pred: int) -> np.ndarray:
    """Voxel counts of every (gt label, pred label) pair, background (0) included."""
    idx = gt.astype(np.int64).ravel() * (n_pred + 1) + pred.astype(np.int64).ravel()
    return np.bincount(idx, minlength=(n_gt + 1) * (n_pred + 1)).reshape(n_gt + 1, n_pred + 1)


def iou_from_overlap(ov: np.ndarray) -> np.ndarray:
    """IoU of every gt x pred object pair (background row and column dropped), as cellpose.metrics does."""
    area_gt = ov.sum(axis=1)[1:, None].astype(float)
    area_pred = ov.sum(axis=0)[None, 1:].astype(float)
    inter = ov[1:, 1:].astype(float)
    union = area_gt + area_pred - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)
    return iou


def match(iou: np.ndarray, th: float):
    """Matched (gt index, pred index) pairs, 0-based: cellpose.metrics._true_positive, which also counts
    only the Hungarian pairs with IoU >= th. The second cost term breaks ties towards higher IoU."""
    from scipy.optimize import linear_sum_assignment

    n_gt, n_pred = iou.shape
    if n_gt == 0 or n_pred == 0:
        return np.zeros(0, int), np.zeros(0, int)
    n_min = min(n_gt, n_pred)
    costs = -(iou >= th).astype(float) - iou / (2 * n_min)
    gi, pi = linear_sum_assignment(costs)
    ok = iou[gi, pi] >= th
    return gi[ok], pi[ok]


def match_centroids(a_um: np.ndarray, b_um: np.ndarray, radius: float):
    """Most pairs of points closer than radius, then the smallest total distance among those."""
    from scipy.optimize import linear_sum_assignment

    if len(a_um) == 0 or len(b_um) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    d = np.sqrt(((a_um[:, None, :] - b_um[None, :, :]) ** 2).sum(-1))
    big = 1e6 + d.max()
    ai, bi = linear_sum_assignment(np.where(d <= radius, d, big))
    ok = d[ai, bi] <= radius
    return ai[ok], bi[ok]


def object_stats(lab: np.ndarray, n: int):
    """Per label 1..n: voxel count, z extent (planes) and centroid (z, y, x voxels)."""
    from scipy import ndimage as ndi

    vol = np.bincount(lab.ravel(), minlength=n + 1)[1:n + 1]
    zext = np.zeros(n, int)
    cen = np.full((n, 3), np.nan)
    for k, sl in enumerate(ndi.find_objects(lab, max_label=n)):
        if sl is None:
            continue
        zext[k] = sl[0].stop - sl[0].start
        pts = np.nonzero(lab[sl] == k + 1)
        cen[k] = [p.mean() + s.start for p, s in zip(pts, sl)]
    return vol, zext, cen


def split_merge(ov: np.ndarray):
    """The 50% rule. A ground-truth object is split if two or more predicted objects each lie more than half
    inside it; a predicted object is a merge if it holds more than half of two or more ground-truth objects."""
    inter = ov[1:, 1:].astype(float)
    area_gt = ov.sum(axis=1)[1:].astype(float)
    area_pred = ov.sum(axis=0)[1:].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pred_in_gt = inter / np.where(area_pred > 0, area_pred, 1)[None, :] > 0.5
        gt_in_pred = inter / np.where(area_gt > 0, area_gt, 1)[:, None] > 0.5
    split_gt = pred_in_gt.sum(axis=1) >= 2
    merge_pred = gt_in_pred.sum(axis=0) >= 2
    return split_gt, merge_pred


def object_contrast(gt_all: np.ndarray, keep_labels, raw: np.ndarray, voxel_um, shell_um: float, offset: float):
    """Per kept label of gt_all: (median inside - offset) / (median of a shell_um shell around it - offset).
    The shell leaves out every labelled voxel, so neighbouring nuclei do not count as background."""
    from scipy import ndimage as ndi

    voxel_um = np.asarray(voxel_um, float)
    pad = np.ceil(shell_um / voxel_um).astype(int) + 1
    slices = ndi.find_objects(gt_all)
    out = {}
    for lab in keep_labels:
        sl = slices[lab - 1] if lab - 1 < len(slices) else None
        if sl is None:
            out[lab] = (np.nan, np.nan, np.nan)
            continue
        lo = [max(0, s.start - p) for s, p in zip(sl, pad)]
        hi = [min(n, s.stop + p) for s, p, n in zip(sl, pad, gt_all.shape)]
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        sub = gt_all[box]
        obj = sub == lab
        d = ndi.distance_transform_edt(~obj, sampling=voxel_um)
        shell = (d > 0) & (d <= shell_um) & (sub == 0)
        r = raw[box].astype(np.float64)
        inside = float(np.median(r[obj])) - offset
        bg = float(np.median(r[shell])) - offset if shell.any() else np.nan
        out[lab] = (inside / bg if bg > 0 else np.nan, inside + offset, bg + offset)
    return out


# --------------------------------------------------------------------------------------
# points (napari CSV)
# --------------------------------------------------------------------------------------
def read_points(path: Path) -> np.ndarray:
    """z, y, x of a napari Points CSV (File > Save Selected Layers): columns axis-0, axis-1, axis-2."""
    if path is None or not Path(path).exists():
        return np.zeros((0, 3))
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return np.zeros((0, 3))
    axes = sorted((k for k in rows[0] if k and k.strip().startswith("axis-")), key=lambda k: int(k.split("-")[1]))
    if len(axes) < 3:
        raise SystemExit(f"{path}: expected napari points columns axis-0, axis-1, axis-2")
    return np.array([[float(r[k]) for k in axes[-3:]] for r in rows])


def labels_at(lab: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """The label under each point (rounded to the nearest voxel); -1 outside the array."""
    if len(pts) == 0:
        return np.zeros(0, int)
    idx = np.round(pts).astype(int)
    inside = np.all((idx >= 0) & (idx < np.array(lab.shape)), axis=1)
    out = np.full(len(pts), -1, int)
    out[inside] = lab[tuple(idx[inside].T)]
    return out


def to_voxels(pts: np.ndarray, gt: np.ndarray, voxel_um, units: str):
    """Points in voxels. 'auto' takes um if that puts clearly more points inside masks: the scale was then
    not set on the Points layer, so napari saved world coordinates."""
    if units == "voxel" or len(pts) == 0:
        return pts, "voxel"
    as_um = pts / np.asarray(voxel_um, float)
    if units == "um":
        return as_um, "um"
    hit_vox = np.mean(labels_at(gt, pts) > 0)
    hit_um = np.mean(labels_at(gt, as_um) > 0)
    return (as_um, "um") if hit_um > hit_vox + 0.25 else (pts, "voxel")


# --------------------------------------------------------------------------------------
# blocks, sidecars, predictions
# --------------------------------------------------------------------------------------
def read_blocks(path) -> dict:
    with open(path, newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def read_sidecars(images: Path | None, bid: str) -> dict:
    """{level: sidecar} from eval_blocks.py cut: images/<level>/<id>.json."""
    out = {}
    if images is None or not images.exists():
        return out
    for d in sorted(images.iterdir()):
        p = d / f"{bid}.json"
        if d.is_dir() and p.exists():
            out[d.name] = json.loads(p.read_text())
    return out


def crop(arr, offset, shape):
    o, s = offset, shape
    return arr[o[0]:o[0] + s[0], o[1]:o[1] + s[1], o[2]:o[2] + s[2]]


def upsample_to_block(lab: np.ndarray, factor, inner_origin_level, block_origin_l0, block_shape) -> np.ndarray:
    """Nearest-neighbour upsampling of a level's inner block onto the L0 block grid."""
    f = [int(v) for v in factor]
    up = lab
    for ax, k in enumerate(f):
        if k > 1:
            up = np.repeat(up, k, axis=ax)
    off = np.asarray(block_origin_l0) - np.asarray(inner_origin_level) * np.asarray(f)
    out = np.zeros(tuple(block_shape), lab.dtype)
    src = up[off[0]:off[0] + block_shape[0], off[1]:off[1] + block_shape[1], off[2]:off[2] + block_shape[2]]
    out[:src.shape[0], :src.shape[1], :src.shape[2]] = src
    return out


def to_block_grid(lab: np.ndarray, block_shape, sidecars: dict, block_origin=None):
    """A prediction (or annotation) on the L0 grid of the block: (labels, level, 'inner' or 'padded')."""
    shape = tuple(lab.shape)
    block_shape = tuple(int(v) for v in block_shape)
    if shape == block_shape:
        return lab, "L0", "inner"
    for level, side in sidecars.items():
        kind = None
        if shape == tuple(side["padded_shape"]):
            lab_in, kind = crop(lab, side["inner_offset"], side["inner_shape"]), "padded"
        elif shape == tuple(side["inner_shape"]):
            lab_in, kind = lab, "inner"
        if kind is None:
            continue
        f = side["factor"]
        if all(int(v) == 1 for v in f):
            if tuple(lab_in.shape) != block_shape:
                continue
            return lab_in, level, kind
        return upsample_to_block(lab_in, f, side["inner_origin"], side["block_origin_l0"], block_shape), level, kind
    for k in (2, 4, 8):  # no sidecars: a coarser level's bare block, when the sizes divide exactly
        if all(b == s * k for b, s in zip(block_shape, shape)):
            return upsample_to_block(lab, (k, k, k), (0, 0, 0), (0, 0, 0), block_shape), f"L{k}", "inner"
    raise ValueError(f"shape {shape} is neither the block {block_shape} nor a padded or bare block of any level "
                     f"(levels with sidecars: {', '.join(sidecars) or 'none; pass --images'})")


def read_run_log(folder: Path) -> dict:
    """{block id: last successful row} of a segment_log.csv (cellpose_pipeline.py segment, run_musam2_blocks.py)."""
    p = folder / "segment_log.csv"
    out = {}
    if not p.exists():
        return out
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            if str(r.get("status", "ok")).strip() != "ok":
                continue
            stem = Path(r.get("file", "")).name
            stem = re.sub(r"\.(tiff?|npy|zarr)$", "", stem, flags=re.I)
            out[stem] = r
    return out


# --------------------------------------------------------------------------------------
# ground truth of one block
# --------------------------------------------------------------------------------------
def load_ground_truth(a, bid: str, block: dict, sidecars: dict, voxel_um, min_vox: int):
    gt_dir = Path(a.gt)
    path = find_file(gt_dir, bid, ("_masks.tif", "_masks.tiff"))
    if path is None:
        return None
    size = tuple(int(block[k]) for k in ("size_z", "size_y", "size_x")) if block and block.get("size_z") else None
    raw_gt = read_tif(path)
    if size and tuple(raw_gt.shape) != size:
        side = sidecars.get("L0")
        if side and tuple(raw_gt.shape) == tuple(side["padded_shape"]):
            log.info("%s: ground truth covers the padded block; cropping it to the block", bid)
            raw_gt = crop(raw_gt, side["inner_offset"], side["inner_shape"])
        else:
            raise SystemExit(f"{path}: shape {raw_gt.shape}, but block {bid} is {size} (blocks.csv)")
    gt_all, gt_ids = relabel(raw_gt)
    n_all = len(gt_ids)

    # census: one point per mask, every point in a mask
    census_raw = read_points(gt_dir / f"{bid}_census.csv")
    unc_raw = read_points(gt_dir / f"{bid}_uncertain.csv")
    census, units_c = to_voxels(census_raw, gt_all, voxel_um, a.points_units)
    unc, units_u = to_voxels(unc_raw, gt_all, voxel_um, a.points_units)
    for kind, units in (("census", units_c), ("uncertain", units_u)):
        if units == "um":
            log.warning("%s: the %s points look saved in um (no scale on the Points layer); converted to voxels",
                        bid, kind)
    lab_c, lab_u = labels_at(gt_all, census), labels_at(gt_all, unc)
    issues = []
    for kind, pts, labs in (("census", census, lab_c), ("uncertain", unc, lab_u)):
        for p, lab in zip(pts, labs):
            if lab <= 0:
                issues.append({"block": bid, "issue": f"{kind} point outside every mask", "label": "",
                               "z": p[0], "y": p[1], "x": p[2]})
    n_points = np.bincount(np.concatenate([lab_c[lab_c > 0], lab_u[lab_u > 0]]).astype(int), minlength=n_all + 1)
    _, _, cen_all = object_stats(gt_all, n_all)
    for k in range(1, n_all + 1):
        if n_points[k] != 1:
            issues.append({"block": bid, "issue": "mask without a point" if n_points[k] == 0
                           else f"mask with {n_points[k]} points", "label": int(gt_ids[k - 1]),
                           "z": cen_all[k - 1][0], "y": cen_all[k - 1][1], "x": cen_all[k - 1][2]})

    # ignore uncertain objects, drop small ones
    ignored = np.zeros(n_all + 1, bool)
    ignored[np.unique(lab_u[lab_u > 0])] = True
    vol_all = np.bincount(gt_all.ravel(), minlength=n_all + 1)
    small = vol_all < min_vox
    small[0] = False
    drop = ignored | small
    keep = np.flatnonzero(~drop)[1:] if n_all else np.zeros(0, int)
    lut = np.zeros(n_all + 1, np.uint32)
    lut[keep] = np.arange(1, len(keep) + 1, dtype=np.uint32)
    gt = lut[gt_all]
    n_gt = len(keep)
    vol, zext, cen = object_stats(gt, n_gt)

    contrast = {}
    raw_img = load_raw_block(a, bid, size or gt.shape, sidecars)
    if raw_img is not None:
        contrast = object_contrast(gt_all, keep, raw_img, voxel_um, a.shell_um, a.background_offset)
    return {"gt": gt, "n_gt": n_gt, "ids": gt_ids[keep - 1] if n_gt else np.zeros(0, int),
            "ignore_region": ignored[gt_all], "vol": vol, "zext": zext, "cen": cen,
            "contrast": [contrast.get(int(k), (np.nan, np.nan, np.nan)) for k in keep],
            "n_ignored": int(ignored[1:].sum()), "n_small": int((small & ~ignored)[1:].sum()), "issues": issues,
            "n_census": len(census), "n_uncertain": len(unc), "n_masks": n_all, "has_raw": raw_img is not None}


def load_raw_block(a, bid: str, block_shape, sidecars: dict):
    """The raw L0 block, for contrast: --raw/<id>.tif (bare block) or images/L0/<id>.tif cropped."""
    raw_dir = Path(a.raw) if a.raw else (Path(a.images).parent / "annotate" if a.images else None)
    if raw_dir is not None:
        p = find_file(raw_dir, bid, (".tif", ".tiff"))
        if p is not None:
            img = read_tif(p)
            if tuple(img.shape) == tuple(block_shape):
                return img
    side = sidecars.get("L0")
    if side and a.images:
        p = Path(a.images) / "L0" / f"{bid}.tif"
        if p.exists():
            img = crop(read_tif(p), side["inner_offset"], side["inner_shape"])
            if tuple(img.shape) == tuple(block_shape):
                return img
    return None


# --------------------------------------------------------------------------------------
# one prediction against one ground truth
# --------------------------------------------------------------------------------------
def score_pair(G: dict, pred_raw: np.ndarray, thresholds, voxel_um, min_vox: int, centroid_um: float):
    pred_all, pred_ids = relabel(pred_raw)
    n_all = len(pred_ids)
    vol_all = np.bincount(pred_all.ravel(), minlength=n_all + 1)
    small = vol_all < min_vox
    in_ign = np.bincount(pred_all[G["ignore_region"]].ravel(), minlength=n_all + 1) > 0.5 * vol_all
    small[0] = in_ign[0] = False
    drop = small | in_ign
    keep = np.flatnonzero(~drop)[1:] if n_all else np.zeros(0, int)
    lut = np.zeros(n_all + 1, np.uint32)
    lut[keep] = np.arange(1, len(keep) + 1, dtype=np.uint32)
    pred = lut[pred_all]
    n_pred = len(keep)
    ids = pred_ids[keep - 1] if n_pred else np.zeros(0, int)

    gt, n_gt = G["gt"], G["n_gt"]
    ov = overlap_matrix(gt, pred, n_gt, n_pred)
    iou = iou_from_overlap(ov)
    rec = {"n_gt": n_gt, "n_pred": n_pred, "n_pred_small": int((small & ~in_ign)[1:].sum()),
           "n_pred_in_ignored": int(in_ign[1:].sum())}
    matches = {}
    for th in sorted(set(thresholds) | set(MSA_THRESHOLDS)):
        gi, pi = match(iou, th)
        matches[th] = (gi, pi)
        tp = len(gi)
        rec[f"tp_{tkey(th)}"] = tp
        rec[f"fp_{tkey(th)}"] = n_pred - tp
        rec[f"fn_{tkey(th)}"] = n_gt - tp
    split_gt, merge_pred = split_merge(ov)
    rec["n_split"] = int(split_gt.sum())
    rec["n_merge"] = int(merge_pred.sum())

    vol_p, zext_p, cen_p = object_stats(pred, n_pred)
    vu = np.asarray(voxel_um, float)
    ci, cj = match_centroids(G["cen"] * vu, cen_p * vu, centroid_um)
    rec["centroid_tp"] = len(ci)
    rec["centroid_fp"] = n_pred - len(ci)
    rec["centroid_fn"] = n_gt - len(ci)

    primary = thresholds[0]
    gi, pi = matches[primary]
    best_iou_gt = iou.max(axis=1) if n_pred else np.zeros(n_gt)
    best_iou_pred = iou.max(axis=0) if n_gt else np.zeros(n_pred)
    match_gt = np.full(n_gt, -1)
    match_gt[gi] = pi
    match_pred = np.full(n_pred, -1)
    match_pred[pi] = gi
    gt_rows, pred_rows = [], []
    for k in range(n_gt):
        c, inside, bg = G["contrast"][k]
        m = match_gt[k]
        gt_rows.append({"label": int(G["ids"][k]), "volume_vox": int(G["vol"][k]),
                        "volume_um3": float(G["vol"][k] * np.prod(vu)), "z_extent": int(G["zext"][k]),
                        "z": G["cen"][k][0], "y": G["cen"][k][1], "x": G["cen"][k][2],
                        "contrast": c, "median_inside": inside, "median_shell": bg,
                        "matched": int(m >= 0), "best_iou": float(best_iou_gt[k]),
                        "pred_label": int(ids[m]) if m >= 0 else "", "split": int(split_gt[k]),
                        "volume_ratio": float(vol_p[m] / G["vol"][k]) if m >= 0 else "",
                        "z_extent_ratio": float(zext_p[m] / G["zext"][k]) if m >= 0 and G["zext"][k] else ""})
    for k in range(n_pred):
        m = match_pred[k]
        pred_rows.append({"label": int(ids[k]), "volume_vox": int(vol_p[k]), "z_extent": int(zext_p[k]),
                          "z": cen_p[k][0], "y": cen_p[k][1], "x": cen_p[k][2], "matched": int(m >= 0),
                          "best_iou": float(best_iou_pred[k]), "gt_label": int(G["ids"][m]) if m >= 0 else "",
                          "merge": int(merge_pred[k])})
    errors = []
    for k in range(n_gt):
        if match_gt[k] < 0:
            errors.append(("missed", G["cen"][k], int(G["ids"][k]), ""))
        if split_gt[k]:
            errors.append(("split", G["cen"][k], int(G["ids"][k]), ""))
    for k in range(n_pred):
        if match_pred[k] < 0:
            errors.append(("false positive", cen_p[k], "", int(ids[k])))
        if merge_pred[k]:
            errors.append(("merge", cen_p[k], "", int(ids[k])))
    return rec, gt_rows, pred_rows, errors


# --------------------------------------------------------------------------------------
# pooling and resampling
# --------------------------------------------------------------------------------------
def count_keys(thresholds):
    keys = ["n_gt", "n_pred", "n_split", "n_merge", "centroid_tp", "centroid_fp", "centroid_fn", "volume_mm3"]
    for th in sorted(set(thresholds) | set(MSA_THRESHOLDS)):
        keys += [f"tp_{tkey(th)}", f"fp_{tkey(th)}", f"fn_{tkey(th)}"]
    return keys


def pooled_metrics(sums: dict, thresholds) -> dict:
    """Metrics from counts summed over blocks; every value may be an array (one per resample)."""
    out = {}
    for th in thresholds:
        k = tkey(th)
        tp, fp, fn = sums[f"tp_{k}"], sums[f"fp_{k}"], sums[f"fn_{k}"]
        out[f"f1_{k}"] = safe_div(2 * tp, 2 * tp + fp + fn)
        out[f"precision_{k}"] = safe_div(tp, tp + fp)
        out[f"recall_{k}"] = safe_div(tp, tp + fn)
        out[f"ap_{k}"] = safe_div(tp, tp + fp + fn)
    aps = [safe_div(sums[f"tp_{tkey(t)}"], sums[f"tp_{tkey(t)}"] + sums[f"fp_{tkey(t)}"] + sums[f"fn_{tkey(t)}"])
           for t in MSA_THRESHOLDS]
    out["msa"] = np.mean(np.stack([np.asarray(v, float) for v in aps]), axis=0)
    out["count_error"] = safe_div(sums["n_pred"], sums["n_gt"]) - 1
    ctp, cfp, cfn = sums["centroid_tp"], sums["centroid_fp"], sums["centroid_fn"]
    out["centroid_f1"] = safe_div(2 * ctp, 2 * ctp + cfp + cfn)
    out["split_rate"] = safe_div(sums["n_split"], sums["n_gt"])
    out["merge_rate"] = safe_div(sums["n_merge"], sums["n_pred"])
    out["fp_per_mm3"] = safe_div(sums[f"fp_{tkey(thresholds[0])}"], sums["volume_mm3"])
    return out


def ci_metric_names(thresholds):
    names = [f"{m}_{tkey(t)}" for t in thresholds for m in CI_METRICS]
    return names + ["msa", "count_error", "centroid_f1", "split_rate", "merge_rate", "fp_per_mm3"]


def stratified_resamples(strata: list[str], n: int, rng) -> np.ndarray:
    """n resamples of block indices, each drawn with replacement within its stratum."""
    groups = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    out = np.empty((n, len(strata)), int)
    col = 0
    for idx in groups.values():
        out[:, col:col + len(idx)] = rng.choice(idx, size=(n, len(idx)), replace=True)
        col += len(idx)
    return out


def block_matrix(recs: list[dict], keys) -> np.ndarray:
    return np.array([[float(r[k]) for k in keys] for r in recs], float).reshape(len(recs), len(keys))


def summarize(recs: list[dict], thresholds, n_boot: int, seed: int, by: str):
    keys = count_keys(thresholds)
    M = block_matrix(recs, keys)
    point = pooled_metrics(dict(zip(keys, M.sum(axis=0))), thresholds)
    lo = hi = {}
    if n_boot > 0 and len(recs) > 1:
        strata = [r[by] if by != "none" else "all" for r in recs]
        idx = stratified_resamples(strata, n_boot, np.random.default_rng(seed))
        sums = M[idx].sum(axis=1)  # (n_boot, n_keys)
        boot = pooled_metrics({k: sums[:, j] for j, k in enumerate(keys)}, thresholds)
        lo = {m: float(np.nanpercentile(v, 2.5)) if np.any(np.isfinite(v)) else np.nan for m, v in boot.items()}
        hi = {m: float(np.nanpercentile(v, 97.5)) if np.any(np.isfinite(v)) else np.nan for m, v in boot.items()}
    return point, lo, hi


def paired(recs_a: dict, recs_b: dict, thresholds, n_boot: int, seed: int, by: str):
    """Differences a - b on the blocks both have, with intervals from the same resamples for both."""
    common = [b for b in recs_a if b in recs_b]
    if not common:
        return None
    keys = count_keys(thresholds)
    A = block_matrix([recs_a[b] for b in common], keys)
    B = block_matrix([recs_b[b] for b in common], keys)
    pa = pooled_metrics(dict(zip(keys, A.sum(axis=0))), thresholds)
    pb = pooled_metrics(dict(zip(keys, B.sum(axis=0))), thresholds)
    diff = {m: float(pa[m] - pb[m]) for m in pa}
    lo = hi = {}
    if n_boot > 0 and len(common) > 1:
        strata = [recs_a[b][by] if by != "none" else "all" for b in common]
        idx = stratified_resamples(strata, n_boot, np.random.default_rng(seed))
        sa, sb = A[idx].sum(axis=1), B[idx].sum(axis=1)
        ba = pooled_metrics({k: sa[:, j] for j, k in enumerate(keys)}, thresholds)
        bb = pooled_metrics({k: sb[:, j] for j, k in enumerate(keys)}, thresholds)
        d = {m: np.asarray(ba[m]) - np.asarray(bb[m]) for m in ba}
        lo = {m: float(np.nanpercentile(v, 2.5)) if np.any(np.isfinite(v)) else np.nan for m, v in d.items()}
        hi = {m: float(np.nanpercentile(v, 97.5)) if np.any(np.isfinite(v)) else np.nan for m, v in d.items()}
    return common, diff, lo, hi


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def parse_preds(items: list[str]) -> list[tuple[str, Path]]:
    out = []
    for it in items:
        if "=" in it and not Path(it).exists():
            name, folder = it.split("=", 1)
        else:
            folder = it
            parts = Path(it).resolve().parts
            name = "/".join(parts[-2:])
        if any(name == n for n, _ in out):
            raise SystemExit(f"two --pred share the name {name!r}; name them: NAME=FOLDER")
        if not Path(folder).is_dir():
            raise SystemExit(f"--pred {it}: {folder} is not a folder")
        out.append((name, Path(folder)))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", required=True,
                   help="ground truth folder: <id>_masks.tif, <id>_census.csv, <id>_uncertain.csv")
    p.add_argument("--pred", nargs="+", required=True, metavar="[NAME=]FOLDER",
                   help="one folder of label TIFFs per configuration; the name defaults to the last two folders, "
                        "e.g. CP1/L0")
    p.add_argument("--out", required=True, help="output folder for the CSVs and error points")
    p.add_argument("--blocks", help="blocks.csv (role, stratum, size); without it every ground-truth block is "
                                    "scored as one stratum")
    p.add_argument("--images", help="images folder from eval_blocks.py cut: sidecars for cropping padded or "
                                    "coarser predictions, and the raw L0 blocks for contrast")
    p.add_argument("--raw", help="folder of the bare raw L0 blocks (<id>.tif) for contrast. Default: annotate/ "
                                 "beside --images")
    p.add_argument("--roles", nargs="+", default=["test"], help="block roles to score. Default: test")
    p.add_argument("--voxel-um", type=float, nargs=3, metavar=("Z", "Y", "X"),
                   help="L0 voxel size. Default: from the L0 sidecars")
    p.add_argument("--iou", type=float, nargs="+", default=[0.5, 0.75, 0.9],
                   help="IoU thresholds; the first is the primary one. Default: 0.5 0.75 0.9")
    p.add_argument("--min-volume-um3", type=float, default=10.0,
                   help="drop smaller objects from ground truth and predictions. Default: 10")
    p.add_argument("--shell-um", type=float, default=2.0, help="background shell for contrast. Default: 2")
    p.add_argument("--background-offset", type=float, default=0.0,
                   help="camera offset subtracted before the contrast ratio (113 for the EdU stack). Default: 0")
    p.add_argument("--contrast-bins", type=float, nargs="+", default=[1.5, 2.5],
                   help="contrast bin edges for recall by contrast. Default: 1.5 2.5")
    p.add_argument("--centroid-um", type=float, default=3.0, help="centroid matching radius. Default: 3")
    p.add_argument("--bootstrap", type=int, default=1000, help="resamples for the intervals (0 = none)")
    p.add_argument("--bootstrap-by", default="stratum", choices=["stratum", "density", "none"],
                   help="resample blocks within these groups. Default: stratum")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reference", help="configuration the others are compared with. Default: the first --pred")
    p.add_argument("--points-units", default="auto", choices=["auto", "voxel", "um"],
                   help="units of the census points; auto detects points saved without the layer scale")
    p.add_argument("--no-errors", action="store_true", help="skip the napari error points")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    out = Path(a.out)
    gt_dir = Path(a.gt)
    images = Path(a.images) if a.images else None
    thresholds = list(dict.fromkeys(a.iou))
    preds = parse_preds(a.pred)
    reference = a.reference or preds[0][0]
    if reference not in [n for n, _ in preds]:
        raise SystemExit(f"--reference {reference} is not one of the --pred names: {', '.join(n for n, _ in preds)}")

    blocks = read_blocks(a.blocks) if a.blocks else {}
    if blocks:
        ids = [b for b, r in blocks.items() if r.get("role", "test") in a.roles]
    else:
        ids = sorted(f.name[:-len("_masks.tif")] for f in gt_dir.glob("*_masks.tif"))
        blocks = {b: {"id": b, "role": "test", "stratum": "all", "density": ""} for b in ids}
    ids = [b for b in ids if find_file(gt_dir, b, ("_masks.tif", "_masks.tiff"))]
    if not ids:
        raise SystemExit(f"no ground truth in {gt_dir} for blocks with role {' or '.join(a.roles)}")

    voxel_um = a.voxel_um
    if voxel_um is None:
        for b in ids:
            side = read_sidecars(images, b).get("L0")
            if side:
                voxel_um = side["voxel_um"]
                break
    if voxel_um is None:
        raise SystemExit("pass --voxel-um Z Y X (or --images with the L0 sidecars)")
    voxel_um = [float(v) for v in voxel_um]
    vox_um3 = float(np.prod(voxel_um))
    min_vox = int(np.ceil(a.min_volume_um3 / vox_um3))
    log.info("%d blocks, %d configurations; voxel %s um, objects under %g um3 (%d voxels) dropped",
             len(ids), len(preds), voxel_um, a.min_volume_um3, min_vox)

    run_logs = {name: read_run_log(folder) for name, folder in preds}
    per_block = {name: {} for name, _ in preds}
    gt_rows_all, pred_rows_all, census_rows = [], [], []
    for bid in ids:
        block = blocks.get(bid, {})
        sidecars = read_sidecars(images, bid)
        G = load_ground_truth(a, bid, block, sidecars, voxel_um, min_vox)
        if G is None:
            continue
        census_rows += G["issues"]
        shape = G["gt"].shape
        volume_mm3 = float(np.prod(shape)) * vox_um3 / 1e9
        log.info("%s (%s, %s): %d masks, %d scored, %d uncertain, %d under the minimum size; census %d points, "
                 "%d issues", bid, block.get("role", ""), block.get("stratum", ""), G["n_masks"], G["n_gt"],
                 G["n_ignored"], G["n_small"], G["n_census"], len(G["issues"]))
        for name, folder in preds:
            path = find_file(folder, bid)
            base = {"config": name, "block": bid, "role": block.get("role", ""), "stratum": block.get("stratum", ""),
                    "density": block.get("density", "")}
            if path is None:
                log.warning("%s: no prediction for %s", name, bid)
                continue
            try:
                lab, level, kind = to_block_grid(read_tif(path), shape, sidecars)
            except ValueError as e:
                log.warning("%s %s: %s", name, bid, e)
                continue
            rec, gt_rows, pred_rows, errors = score_pair(G, lab, thresholds, voxel_um, min_vox, a.centroid_um)
            rec.update(base, level=level, prediction=kind, volume_mm3=volume_mm3, n_gt_ignored=G["n_ignored"],
                       n_gt_small=G["n_small"])
            run = run_logs[name].get(bid) or run_logs[name].get(path.stem)
            if run:
                try:
                    mvox = float(np.prod([int(v) for v in str(run.get("shape", "")).split("x") if v])) / 1e6
                except ValueError:
                    mvox = np.nan
                rec["seconds"] = float(run.get("seconds") or np.nan)
                rec["mvox"] = mvox
                rec["gpu_s_per_mvox"] = rec["seconds"] / mvox if mvox else np.nan
                rec["gpu_peak_mb"] = float(run["gpu_peak_mb"]) if run.get("gpu_peak_mb") not in (None, "") else np.nan
            for k in thresholds:
                t = tkey(k)
                tp, fp, fn = rec[f"tp_{t}"], rec[f"fp_{t}"], rec[f"fn_{t}"]
                rec[f"f1_{t}"] = safe_div(2 * tp, 2 * tp + fp + fn)
                rec[f"precision_{t}"] = safe_div(tp, tp + fp)
                rec[f"recall_{t}"] = safe_div(tp, tp + fn)
                rec[f"ap_{t}"] = safe_div(tp, tp + fp + fn)
            rec["msa"] = nanmean([safe_div(rec[f"tp_{tkey(t)}"], rec[f"tp_{tkey(t)}"] + rec[f"fp_{tkey(t)}"]
                                           + rec[f"fn_{tkey(t)}"]) for t in MSA_THRESHOLDS])
            rec["count_error"] = safe_div(rec["n_pred"], rec["n_gt"]) - 1
            rec["centroid_f1"] = safe_div(2 * rec["centroid_tp"], 2 * rec["centroid_tp"] + rec["centroid_fp"]
                                          + rec["centroid_fn"])
            rec["fp_per_mm3"] = rec[f"fp_{tkey(thresholds[0])}"] / volume_mm3
            per_block[name][bid] = rec
            gt_rows_all += [{**base, **r} for r in gt_rows]
            pred_rows_all += [{**base, **r} for r in pred_rows]
            if not a.no_errors:
                safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
                err_rows = [{"index": i, "axis-0": c[0], "axis-1": c[1], "axis-2": c[2], "error": kind_,
                             "gt_label": gl, "pred_label": pl} for i, (kind_, c, gl, pl) in enumerate(errors)]
                write_csv(out / "errors" / safe / f"{bid}_errors.csv", err_rows,
                          ["index", "axis-0", "axis-1", "axis-2", "error", "gt_label", "pred_label"])
            log.info("  %-14s %s %-6s F1@%s %.3f  AP@0.75 %s  pred %d gt %d", name, level, kind, thresholds[0],
                     rec[f"f1_{tkey(thresholds[0])}"],
                     f"{rec['ap_75']:.3f}" if "ap_75" in rec and not np.isnan(rec["ap_75"]) else "-",
                     rec["n_pred"], rec["n_gt"])

    by = a.bootstrap_by
    summary_rows, strata_rows, contrast_rows, paired_rows = [], [], [], []
    bins = [-np.inf] + sorted(a.contrast_bins) + [np.inf]
    bin_names = ([f"<{bins[1]:g}"] + [f"{lo_:g}-{hi_:g}" for lo_, hi_ in zip(bins[1:-2], bins[2:-1])]
                 + [f">={bins[-2]:g}"])
    for name, _ in preds:
        recs = list(per_block[name].values())
        if not recs:
            continue
        point, lo, hi = summarize(recs, thresholds, a.bootstrap, a.seed, by)
        n_gt = sum(r["n_gt"] for r in recs)
        n_pred = sum(r["n_pred"] for r in recs)
        for m in ci_metric_names(thresholds):
            summary_rows.append({"config": name, "metric": m, "value": point[m], "ci_low": lo.get(m, np.nan),
                                 "ci_high": hi.get(m, np.nan), "n_blocks": len(recs), "n_gt": n_gt, "n_pred": n_pred})
        empty = [r for r in recs if r["stratum"] == "empty"]
        extra = {
            "fp_per_mm3_empty": safe_div(sum(r[f"fp_{tkey(thresholds[0])}"] for r in empty),
                                         sum(r["volume_mm3"] for r in empty)) if empty else np.nan,
            "n_split": sum(r["n_split"] for r in recs), "n_merge": sum(r["n_merge"] for r in recs),
        }
        mine = [g for g in gt_rows_all if g["config"] == name]
        vr = [g["volume_ratio"] for g in mine if g["volume_ratio"] != ""]
        zr = [g["z_extent_ratio"] for g in mine if g["z_extent_ratio"] != ""]
        extra["volume_ratio_median"] = float(np.median(vr)) if vr else np.nan
        extra["z_extent_ratio_median"] = float(np.median(zr)) if zr else np.nan
        timed = [r for r in recs if np.isfinite(r.get("seconds", np.nan)) and np.isfinite(r.get("mvox", np.nan))]
        if timed:
            secs, mvox = sum(r["seconds"] for r in timed), sum(r["mvox"] for r in timed)
            extra["gpu_s_per_mvox"] = secs / mvox if mvox else np.nan
            lv = re.fullmatch(r"L(\d+)", str(timed[0]["level"]))
            f = max(1, int(lv.group(1))) if lv else 1
            mvox_per_mm3 = 1e9 / (vox_um3 * f ** 3) / 1e6
            extra["gpu_s_per_mm3"] = extra["gpu_s_per_mvox"] * mvox_per_mm3
            peaks = [r["gpu_peak_mb"] for r in timed if np.isfinite(r.get("gpu_peak_mb", np.nan))]
            extra["gpu_peak_mb"] = max(peaks) if peaks else np.nan
            extra["seconds_total"] = secs
        for m, v in extra.items():
            summary_rows.append({"config": name, "metric": m, "value": v, "ci_low": np.nan, "ci_high": np.nan,
                                 "n_blocks": len(recs), "n_gt": n_gt, "n_pred": n_pred})
        for s in sorted({r["stratum"] for r in recs}):
            sr = [r for r in recs if r["stratum"] == s]
            sums = dict(zip(count_keys(thresholds), block_matrix(sr, count_keys(thresholds)).sum(axis=0)))
            pm = pooled_metrics(sums, thresholds)
            strata_rows.append({"config": name, "stratum": s, "n_blocks": len(sr), "n_gt": int(sums["n_gt"]),
                                "n_pred": int(sums["n_pred"]), **{k: pm[k] for k in ci_metric_names(thresholds)}})
        cvals = np.array([g["contrast"] if g["contrast"] != "" else np.nan for g in mine], float)
        matched = np.array([g["matched"] for g in mine], int)
        if np.any(np.isfinite(cvals)):
            which = np.digitize(cvals, bins[1:-1])
            for k, bn in enumerate(bin_names):
                sel = (which == k) & np.isfinite(cvals)
                contrast_rows.append({"config": name, "contrast_bin": bn, "n_gt": int(sel.sum()),
                                      "recall": float(matched[sel].mean()) if sel.any() else np.nan})
            sel = ~np.isfinite(cvals)
            if sel.any():
                contrast_rows.append({"config": name, "contrast_bin": "unknown", "n_gt": int(sel.sum()),
                                      "recall": float(matched[sel].mean())})
        if name != reference:
            res = paired(per_block[name], per_block[reference], thresholds, a.bootstrap, a.seed, by)
            if res:
                common, diff, plo, phi = res
                for m in ci_metric_names(thresholds):
                    paired_rows.append({"config": name, "reference": reference, "metric": m, "difference": diff[m],
                                        "ci_low": plo.get(m, np.nan), "ci_high": phi.get(m, np.nan),
                                        "n_blocks": len(common)})

    block_rows = [r for name, _ in preds for r in per_block[name].values()]
    fields = ["config", "block", "role", "stratum", "density", "level", "prediction", "n_gt", "n_pred"]
    for r in block_rows:
        fields += [k for k in r if k not in fields and not k.startswith("_")]
    write_csv(out / "per_block.csv", block_rows, fields)
    write_csv(out / "per_object_gt.csv", gt_rows_all)
    write_csv(out / "per_object_pred.csv", pred_rows_all)
    write_csv(out / "summary.csv", summary_rows, ["config", "metric", "value", "ci_low", "ci_high", "n_blocks",
                                                  "n_gt", "n_pred"])
    write_csv(out / "strata.csv", strata_rows)
    write_csv(out / "contrast.csv", contrast_rows, ["config", "contrast_bin", "n_gt", "recall"])
    write_csv(out / "paired.csv", paired_rows, ["config", "reference", "metric", "difference", "ci_low", "ci_high",
                                                "n_blocks"])
    write_csv(out / "census_check.csv", census_rows, ["block", "issue", "label", "z", "y", "x"])
    params = {k: v for k, v in vars(a).items()}
    params.update(voxel_um=voxel_um, min_voxels=min_vox, reference=reference, blocks_scored=ids,
                  configs={n: str(f) for n, f in preds},
                  env={"timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                       "python": platform.python_version(), "numpy": np.__version__},
                  matching="cellpose.metrics._true_positive (Hungarian on IoU), reimplemented without torch")
    out.mkdir(parents=True, exist_ok=True)
    (out / "score_params.json").write_text(json.dumps(params, indent=2, default=str))

    key = f"f1_{tkey(thresholds[0])}"
    log.info("F1 at IoU %g over all scored blocks (95%% interval):", thresholds[0])
    for r in summary_rows:
        if r["metric"] == key:
            log.info("  %-16s %.3f (%.3f-%.3f)  %d blocks, %d nuclei", r["config"], r["value"], r["ci_low"],
                     r["ci_high"], r["n_blocks"], r["n_gt"])
    if census_rows:
        log.warning("%d census issues: see %s", len(census_rows), out / "census_check.csv")
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
