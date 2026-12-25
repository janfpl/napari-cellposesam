#!/usr/bin/env python3
"""colabel-cells: which proliferating (EdU+) nuclei co-label with nuclear markers (e.g. Sox9, Olig2).

Object-based co-labelling for terabyte-scale Luxendo .lux.h5 light-sheet volumes, without
segmentation masks. All the markers are nuclear, so each nucleus is measured in a sphere at
its centre:

1. detect: find nucleus centres in the reference channel (EdU) block by block: a
   difference-of-Gaussians blob filter tuned to the nucleus diameter, local maxima, blocks
   outside the tissue skipped (from the coarsest pyramid level). For every candidate, every
   channel is measured in a sphere (0.6 x the nuclear radius, so it stays inside the nucleus)
   and in a background shell around it (1.5-2.5 x the radius, 25th percentile so neighbouring
   nuclei don't count). The same measurement at random tissue positions gives an empirical
   null for each channel. Blocks are written as they finish, so an interrupted run resumes.
2. classify: a candidate is EdU+ and then Sox9+ / Olig2+ when its contrast (sphere mean over
   local background, which cancels depth attenuation) passes a threshold. Without single-stain
   or no-primary controls nothing in the data says where "positive" starts: random tissue
   positions (the empirical null) only show where background ends, and EdU- nuclei often
   carry faint nonspecific signal above it. So the automatic thresholds (by default
   mode + k x lower-side SD of the null, robust to positive nuclei among the random positions,
   and at least --min-fold x the background contrast; a two-population mixture fit and Otsu are reported as cross-checks,
   with a warning when they disagree) are provisional.
3. review / calibrate: score a blinded, class-balanced sample of cells by eye in napari;
   calibrate sets each threshold to agree best with your calls (cross-validated kappa), and
   classify uses it from then on. Your blinded calls stand in for the missing controls.
4. review --name validation / agreement: score a second, independent blinded sample and
   report the agreement (Cohen's kappa, sensitivity, specificity) of the calibrated calls.
5. view: the channels in napari with the cells as points coloured by class.

Run the channels through shifter first: a few-micron chromatic offset between channels turns
positive nuclei negative at this scale (or pass --offset for a known whole-voxel shift).

Example:

  colabel-cells run --ref EdU=ch0.lux.h5 --marker Sox9=ch1.lux.h5 --marker Olig2=ch2.lux.h5 \\
      --out results/animal1 --nucleus-diameter-um 8 --workers 16
  colabel-cells review --out results/animal1 --n 150          # calibration round
  colabel-cells view --out results/animal1 --review           # score review.csv: 1 / 0 per channel
  colabel-cells calibrate --out results/animal1
  colabel-cells classify --out results/animal1                # now with the calibrated thresholds
  colabel-cells review --out results/animal1 --name validation --n 150
  colabel-cells view --out results/animal1 --review --name validation
  colabel-cells agreement --out results/animal1 --name validation
  colabel-cells combine results/*/ --out results/all.csv      # one row per animal

Calibrate on one or two animals, then reuse their thresholds for the rest with --threshold
(only when imaging and staining were identical), validating each animal with a small round.

Every subcommand accepts --config params.json; command-line flags win.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

log = logging.getLogger("colabel")

SCORES = ("ratio", "net")
METHODS = ("null", "gmm", "otsu")


# --------------------------------------------------------------------------------------
# volumes
# --------------------------------------------------------------------------------------
def _lux():
    from napari_cellposesam import _luxendo

    return _luxendo


def level_info(path, level):
    """(dataset name, (fz, fy, fx) factors vs full resolution, metadata) of a pyramid level.

    level: 0 / 'Data' for full resolution, N for the Nth pyramid level (finest first), or a
    dataset name such as 'Data_2_2_1'.
    """
    import h5py

    lux = _lux()
    with h5py.File(str(path), "r") as f:
        levels = lux.detect_pyramid_levels(f)
        meta = lux.parse_h5_metadata(f)
        if str(level) in ("0", "Data"):
            return "Data", (1, 1, 1), meta, f["Data"].shape
        if str(level).isdigit():
            i = int(level)
            if i > len(levels):
                raise SystemExit(f"{path}: has {len(levels)} pyramid levels, not {i}")
            name, fw, fh, fd = levels[i - 1]
        else:
            match = [lv for lv in levels if lv[0] == level]
            if not match:
                raise SystemExit(f"{path}: no dataset {level} (has Data, {', '.join(lv[0] for lv in levels)})")
            name, fw, fh, fd = match[0]
        return name, (fd, fh, fw), meta, f[name].shape


def coarsest_level(path):
    import h5py

    with h5py.File(str(path), "r") as f:
        levels = _lux().detect_pyramid_levels(f)
    if not levels:
        return None
    name, fw, fh, fd = levels[-1]
    return name, (fd, fh, fw)


_handles: dict = {}


def _dataset(path, name):
    import h5py

    key = str(path)
    f = _handles.get(key)
    if f is None:
        f = _handles[key] = h5py.File(key, "r")
    return f[name]


def read_padded(ds, start, stop):
    """ds[start:stop] as float32, NaN where the window leaves the volume."""
    start, stop = np.asarray(start), np.asarray(stop)
    shape = np.asarray(ds.shape)
    out = np.full(tuple(stop - start), np.nan, np.float32)
    lo, hi = np.maximum(start, 0), np.minimum(stop, shape)
    if np.all(hi > lo):
        src = tuple(slice(a, b) for a, b in zip(lo, hi))
        dst = tuple(slice(a - s, b - s) for a, b, s in zip(lo, hi, start))
        out[dst] = ds[src]
    return out


# --------------------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------------------
def ellipsoid_offsets(r_in, r_out):
    """Integer (dz, dy, dx) offsets with r_in < ellipsoidal distance <= r_out (radii per axis)."""
    r_out = np.maximum(np.asarray(r_out, float), 1e-6)
    ext = np.ceil(r_out).astype(int)
    grid = np.stack(np.meshgrid(*[np.arange(-e, e + 1) for e in ext], indexing="ij"), -1).reshape(-1, 3)
    d_out = np.sum((grid / r_out) ** 2, axis=1)
    keep = d_out <= 1
    if r_in is not None:
        r_in = np.maximum(np.asarray(r_in, float), 1e-6)
        keep &= np.sum((grid / r_in) ** 2, axis=1) > 1
    off = grid[keep]
    if len(off) == 0 and r_in is None:
        off = np.zeros((1, 3), int)
    return off


def geometry(voxel, diameter_um, sphere_frac, shell):
    """Radii, offsets, filter sigmas and the halo every block needs, in voxels of the level."""
    r = (diameter_um / 2) / np.asarray(voxel, float)
    sphere = ellipsoid_offsets(None, sphere_frac * r)
    shell_off = ellipsoid_offsets(shell[0] * r, shell[1] * r)
    if len(shell_off) == 0:
        raise SystemExit("the background shell holds no voxels: increase --shell or the nucleus diameter")
    s1 = r / math.sqrt(3)  # the scale at which a Laplacian of Gaussian peaks for a ball of radius r
    s2 = 1.6 * s1
    footprint = ellipsoid_offsets(None, np.maximum(r, 1))  # peaks at least one radius apart
    reach = np.max(np.abs(np.concatenate([sphere, shell_off, footprint])), axis=0)
    halo = np.maximum(reach, np.ceil(4 * s2)).astype(int) + 1
    return dict(r=r, sphere=sphere, shell=shell_off, s1=s1, s2=s2, footprint=footprint, halo=halo)


# --------------------------------------------------------------------------------------
# per-block detection and measurement
# --------------------------------------------------------------------------------------
def measure(arr, pts, sphere, shell):
    """(sphere mean, background) of `arr` around each point (block coordinates); NaN-aware."""
    if len(pts) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    shape = np.asarray(arr.shape)

    def gather(off):
        idx = pts[:, None, :] + off[None, :, :]
        inside = np.all((idx >= 0) & (idx < shape), axis=-1)
        idx = np.clip(idx, 0, shape - 1)
        vals = arr[idx[..., 0], idx[..., 1], idx[..., 2]]
        return np.where(inside, vals, np.nan)

    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(gather(sphere), axis=1)
            bg = np.nanpercentile(gather(shell), 25, axis=1)
    return mean.astype(np.float32), bg.astype(np.float32)


def blobness(sm, pts, r):
    """Hessian test at each point of the smoothed image: lambda_max / lambda_min, both in units of
    the nuclear radius per axis. ~1 for a round bright blob, ~0 along an edge or a ridge (such as
    the tissue surface), 0 where the image is not curved down in every direction."""
    if len(pts) == 0:
        return np.zeros(0)
    r = np.asarray(r, float)
    shape = np.asarray(sm.shape)

    def f(off):
        idx = np.clip(pts + np.asarray(off), 0, shape - 1)
        return sm[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float64)

    eye = np.eye(3, dtype=int)
    c = f((0, 0, 0))
    H = np.zeros((len(pts), 3, 3))
    for i in range(3):
        H[:, i, i] = (f(eye[i]) - 2 * c + f(-eye[i])) * r[i] ** 2
        for j in range(i + 1, 3):
            v = (f(eye[i] + eye[j]) - f(eye[i] - eye[j]) - f(-eye[i] + eye[j]) + f(-eye[i] - eye[j])) / 4
            H[:, i, j] = H[:, j, i] = v * r[i] * r[j]
    ev = np.linalg.eigvalsh(H)  # ascending: ev[:, 0] most negative
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where((ev[:, 2] < 0) & (ev[:, 0] < 0), ev[:, 2] / ev[:, 0], 0.0)
    return b


def process_block(task):
    """Detect and measure one block; writes its CSVs and returns (block id, n cells, n null)."""
    import pandas as pd
    from scipy import ndimage as ndi

    p = task["params"]
    core0, core1 = np.asarray(task["start"]), np.asarray(task["stop"])
    halo = np.asarray(p["geom"]["halo"])
    g = {k: np.asarray(v) for k, v in p["geom"].items()}
    lo, hi = core0 - halo, core1 + halo
    channels = p["channels"]  # [(name, path, dataset, offset)], reference first

    ref_name, ref_path, ref_ds, _ = channels[0]
    ref = read_padded(_dataset(ref_path, ref_ds), lo, hi)
    valid = ~np.isnan(ref)
    filled = np.where(valid, ref, np.nanmedian(ref) if valid.any() else 0).astype(np.float32)
    sm1 = ndi.gaussian_filter(filled, g["s1"], mode="nearest")
    dog = sm1 - ndi.gaussian_filter(filled, g["s2"], mode="nearest")

    core = tuple(slice(h, h + (b - a)) for h, a, b in zip(halo, core0, core1))
    core_valid = valid[core]
    rows, null_rows = [], []
    tissue_thr = p.get("tissue_value")
    if core_valid.any():
        d = dog[valid]
        med = float(np.median(d))
        noise = 1.4826 * float(np.median(np.abs(d - med))) or float(np.std(d)) or 1.0
        # a box (separable, so fast) about one nuclear radius each way: one peak per nucleus
        size = tuple(int(v) for v in 2 * np.abs(g["footprint"]).max(axis=0) + 1)
        peak = (dog == ndi.maximum_filter(dog, size=size, mode="nearest")) & (dog > med + p["min_snr"] * noise)
        peak &= valid
        inner = np.zeros_like(peak)
        inner[core] = True
        pts = np.argwhere(peak & inner)
        blob = blobness(sm1, pts, g["r"])
        keep = blob >= p["min_blobness"]
        pts, blob = pts[keep], blob[keep]

        # empirical null: random positions in the tissue of this block's core
        rng = np.random.default_rng(abs(hash(tuple(core0))) % (2**32))
        cand = np.argwhere(core_valid)
        if tissue_thr is not None:
            cand = cand[sm1[core][core_valid] > tissue_thr]
        nnull = min(p["null_per_block"], len(cand))
        null_pts = cand[rng.choice(len(cand), nnull, replace=False)] + halo if nnull else np.zeros((0, 3), int)

        for which, P in (("cell", pts), ("null", null_pts)):
            if len(P) == 0:
                continue
            out = {"z": P[:, 0] - halo[0] + core0[0], "y": P[:, 1] - halo[1] + core0[1],
                   "x": P[:, 2] - halo[2] + core0[2]}
            if which == "cell":
                out["dog_snr"] = (dog[tuple(P.T)] - med) / noise
                out["blobness"] = blob
            for name, path, ds, offset in channels:
                arr = ref if name == ref_name else read_padded(
                    _dataset(path, ds), lo + np.asarray(offset), hi + np.asarray(offset))
                mean, bg = measure(arr, P, g["sphere"], g["shell"])
                out[f"{name}_mean"], out[f"{name}_bg"] = mean, bg
            (rows if which == "cell" else null_rows).append(pd.DataFrame(out))

    cols = ["z", "y", "x", "dog_snr", "blobness"] + [f"{c[0]}_{s}" for c in channels for s in ("mean", "bg")]
    cells = pd.concat(rows) if rows else pd.DataFrame(columns=cols)
    null = pd.concat(null_rows) if null_rows else pd.DataFrame(columns=[c for c in cols if c not in ("dog_snr", "blobness")])
    bdir = Path(task["block_dir"])
    tmp = bdir / f"{task['id']}.tmp"
    cells.to_csv(tmp.with_suffix(".cells.tmp"), index=False)
    null.to_csv(tmp.with_suffix(".null.tmp"), index=False)
    os.replace(tmp.with_suffix(".null.tmp"), bdir / f"{task['id']}.null.csv")
    os.replace(tmp.with_suffix(".cells.tmp"), bdir / f"{task['id']}.cells.csv")  # last: marks it done
    return task["id"], len(cells), len(null)


# --------------------------------------------------------------------------------------
# run / detect
# --------------------------------------------------------------------------------------
def _named(items, what):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"{what} must be NAME=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def tissue_mask(ref_path, level_factors, thr_scale):
    """Coarse tissue mask (Otsu on the coarsest pyramid level) -> (mask, coarse factors vs the
    analysed level, intensity threshold) or (None, None, None) without pyramids."""
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu

    c = coarsest_level(ref_path)
    if c is None:
        return None, None, None
    name, cf = c
    rel = np.asarray(cf) / np.asarray(level_factors)
    if np.any(rel < 1):
        return None, None, None
    arr = _dataset(ref_path, name)[...].astype(np.float32)
    sm = ndi.gaussian_filter(arr, 1)
    lg = np.log1p(np.clip(sm, 0, None))
    t = threshold_otsu(lg) if lg.max() > lg.min() else lg.min()
    t = t + math.log(thr_scale) if thr_scale and thr_scale != 1 else t
    mask = ndi.binary_dilation(lg > t, iterations=1)
    return mask, rel, float(np.expm1(t))


def check_blocks(out, run_params, restart):
    """Finished blocks are reused only when they were made with the same settings: stop when
    they differ, or delete them with `restart`."""
    old = [f for f in (Path(out) / "blocks").glob("b_*") if f.suffix in (".csv", ".tmp")]
    if restart:
        for f in old:
            f.unlink()
        return
    if not old:
        return
    path = Path(out) / "params.json"
    before = json.loads(path.read_text()) if path.exists() else {}
    now = json.loads(json.dumps(run_params))  # tuples become lists, as in the file
    # "level" is how the dataset was asked for (1 or Data_2_2_1); "dataset" is what was read
    changed = [k for k in now if k != "level" and before.get(k) != now[k]]
    if changed:
        diff = "\n".join(f"  {k}: {before.get(k)} -> {now[k]}" for k in changed)
        raise SystemExit(f"{out} holds detections made with other settings:\n{diff}\n"
                         "use a new --out folder, or --restart to delete them and detect again "
                         "(review sheets and calibration in this folder would no longer match)")


def cmd_detect(a):
    if not a.ref or not a.marker or not a.out:
        raise SystemExit("run/detect need --ref NAME=FILE, --marker NAME=FILE (one or more) and --out")
    ref = _named([a.ref], "--ref")
    markers = _named(a.marker, "--marker")
    offsets = {k: [int(x) for x in v.split(",")] for k, v in _named(a.offset, "--offset").items()}
    if len(ref) != 1 or not markers:
        raise SystemExit("give one --ref NAME=FILE and at least one --marker NAME=FILE")
    names = [*ref, *markers]
    if len(set(names)) != len(names):
        raise SystemExit("channel names must differ")
    paths = {**ref, **markers}
    out = Path(a.out)
    (out / "blocks").mkdir(parents=True, exist_ok=True)

    infos = {n: level_info(p, a.level) for n, p in paths.items()}
    ref_name = names[0]
    ds_name, factors, meta, shape = infos[ref_name]
    for n, (_, f, _, s) in infos.items():
        if s != shape or f != factors:
            raise SystemExit(f"{n}: shape {s} at level {a.level} differs from {ref_name}'s {shape}")
    if a.voxel_size:
        voxel0 = tuple(float(v) for v in a.voxel_size)
    elif meta.get("voxel_size_um"):
        voxel0 = tuple(meta["voxel_size_um"])
    else:
        raise SystemExit(f"{paths[ref_name]} has no voxel size in its metadata: pass --voxel-size Z Y X (µm)")
    voxel = tuple(v * f for v, f in zip(voxel0, factors))
    geom = geometry(voxel, a.nucleus_diameter_um, a.sphere_frac, a.shell)
    log.info("level %s (%s): shape %s, voxel %s µm; nucleus radius %s voxels; halo %s",
             a.level, ds_name, shape, tuple(round(v, 3) for v in voxel),
             tuple(round(float(x), 2) for x in geom["r"]), tuple(int(h) for h in geom["halo"]))
    if np.any(geom["r"] * a.sphere_frac < 0.5):
        log.warning("the measurement sphere is under one voxel along some axis: use a finer --level")

    mask, rel, tissue_value = (None, None, None)
    if not a.no_tissue_mask:
        mask, rel, tissue_value = tissue_mask(paths[ref_name], factors, a.tissue_threshold_scale)
        if mask is None:
            log.info("no coarser pyramid level: every block is processed")
        else:
            log.info("tissue: %.1f%% of the coarse volume (threshold %.1f)", 100 * mask.mean(), tissue_value)

    block = np.asarray(a.block, int)
    run_params = dict(channels=names, reference=ref_name, files={n: str(Path(p).resolve()) for n, p in paths.items()},
                      level=str(a.level), dataset=ds_name, level_factors=factors, shape=list(shape),
                      voxel_um_full_res=voxel0, voxel_um=voxel, nucleus_diameter_um=a.nucleus_diameter_um,
                      sphere_frac=a.sphere_frac, shell=a.shell, min_snr=a.min_snr, min_blobness=a.min_blobness, block=block.tolist(),
                      offsets_vox=offsets, tissue_value=tissue_value, null_per_block=a.null_per_block)
    check_blocks(out, run_params, a.restart)

    starts = [range(0, s, b) for s, b in zip(shape, block)]
    tasks, skipped = [], 0
    params = dict(geom={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in geom.items()},
                  channels=[(n, str(Path(paths[n]).resolve()), ds_name, offsets.get(n, [0, 0, 0])) for n in names],
                  min_snr=a.min_snr, min_blobness=a.min_blobness, null_per_block=a.null_per_block, tissue_value=tissue_value)
    for st in itertools.product(*starts):
        st = np.asarray(st)
        sp = np.minimum(st + block, shape)
        if mask is not None:
            c0 = np.floor(st / rel).astype(int)
            c1 = np.maximum(np.ceil(sp / rel).astype(int), c0 + 1)
            if not mask[c0[0]:c1[0], c0[1]:c1[1], c0[2]:c1[2]].any():
                skipped += 1
                continue
        bid = "b_" + "_".join(str(int(v)) for v in st)
        if (out / "blocks" / f"{bid}.cells.csv").exists():
            continue
        tasks.append(dict(id=bid, start=st.tolist(), stop=sp.tolist(), params=params, block_dir=str(out / "blocks")))
    total = int(np.prod([len(s) for s in starts]))
    log.info("%d blocks: %d outside the tissue, %d to do (%d done before)", total, skipped, len(tasks),
             total - skipped - len(tasks))

    (out / "params.json").write_text(json.dumps(run_params, indent=2))

    t0, done = time.time(), 0
    if a.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(process_block, t) for t in tasks]
            for fut in as_completed(futs):
                fut.result()
                done += 1
                _progress(done, len(tasks), t0)
    else:
        for t in tasks:
            process_block(t)
            done += 1
            _progress(done, len(tasks), t0)
    merge_blocks(out, run_params)


def _progress(done, total, t0):
    if done == total or done % max(1, total // 50) == 0:
        el = time.time() - t0
        log.info("blocks %d/%d, %.0f s elapsed, ~%.0f s left", done, total, el, el / done * (total - done))


def merge_blocks(out, run_params):
    """Merge block CSVs, drop duplicate peaks across block edges, add µm coordinates."""
    import pandas as pd
    from scipy.spatial import cKDTree

    bdir = Path(out) / "blocks"
    cells = [pd.read_csv(f) for f in sorted(bdir.glob("*.cells.csv"))]
    null = [pd.read_csv(f) for f in sorted(bdir.glob("*.null.csv"))]
    cells = pd.concat([c for c in cells if len(c)], ignore_index=True) if any(len(c) for c in cells) else pd.DataFrame()
    null = pd.concat([n for n in null if len(n)], ignore_index=True) if any(len(n) for n in null) else pd.DataFrame()
    voxel = np.asarray(run_params["voxel_um"])
    for df in (cells, null):
        if len(df):
            for i, ax in enumerate("zyx"):
                df[f"{ax}_um"] = df[ax] * voxel[i]
    if len(cells):
        cells = cells.sort_values("dog_snr", ascending=False).reset_index(drop=True)
        tree = cKDTree(cells[["z_um", "y_um", "x_um"]].to_numpy())
        drop = set()
        for i, j in sorted(tree.query_pairs(run_params["nucleus_diameter_um"] / 2)):
            if i not in drop:
                drop.add(j)  # j has the lower DoG response (sorted)
        if drop:
            log.info("dropped %d duplicate peaks closer than a nuclear radius", len(drop))
        cells = cells.drop(index=sorted(drop)).sort_values(["z", "y", "x"]).reset_index(drop=True)
        cells.insert(0, "cell_id", np.arange(len(cells)))
    cells.to_csv(Path(out) / "candidates.csv", index=False)
    null.to_csv(Path(out) / "null.csv", index=False)
    log.info("%d candidate nuclei, %d null samples -> %s", len(cells), len(null), out)


# --------------------------------------------------------------------------------------
# classify
# --------------------------------------------------------------------------------------
def score(df, ch, kind):
    """log contrast of channel `ch`: log(sphere mean / background) or log1p(max(net, 0))."""
    m, b = df[f"{ch}_mean"].to_numpy(float), df[f"{ch}_bg"].to_numpy(float)
    if kind == "ratio":
        return np.log((np.clip(m, 0, None) + 1) / (np.clip(b, 0, None) + 1))
    return np.log1p(np.clip(m - b, 0, None))


def null_threshold(null_scores, k, min_fold=None):
    """mode + k sigma of the background contrast at random tissue positions, and at least
    `min_fold` x the background contrast (ratio score only).

    Random positions also land on and next to positive nuclei, which only adds high values,
    and for a dense marker (Sox9 or Olig2 in many regions) that is a large share. So the
    background is taken from the lower side alone: its mode (density peak), and its spread
    from the values below the mode, mirrored.
    """
    from scipy.stats import gaussian_kde

    x = null_scores[np.isfinite(null_scores)]
    if len(x) < 20:
        return None, {}
    sub = np.random.default_rng(0).choice(x, min(len(x), 5000), replace=False)
    lo, hi = np.percentile(x, [0.5, 99.5])
    grid = np.linspace(lo, hi, 1024)
    mode = float(grid[np.argmax(gaussian_kde(sub)(grid))])
    below = x[x <= mode] - mode
    sigma = float(np.sqrt(np.mean(below ** 2))) if len(below) >= 10 else float(np.std(x))
    t = mode + k * sigma
    # "detectably above background" is a noise criterion: negative nuclei often carry faint
    # nonspecific signal that passes it, hence a minimum fold over background as well
    floor = mode + math.log(min_fold) if min_fold else None
    limited_by = "fold" if floor is not None and floor > t else "sd"
    t = max(t, floor) if floor is not None else t
    return t, dict(null_mode=mode, null_sigma_lower=sigma, k=k, min_fold=min_fold, limited_by=limited_by,
                   n_null=int(len(x)), pct_null_above=100 * float((x > t).mean()))


def gmm_threshold(x):
    """Two-component Gaussian mixture on the log contrast: threshold where the posterior of the
    upper component reaches 0.5, with Ashman's D (> 2: clearly separated) and the BIC gain."""
    from sklearn.mixture import GaussianMixture

    x = x[np.isfinite(x)]
    if len(x) < 30:
        return None, {}
    X = x[:, None]
    g2 = GaussianMixture(2, random_state=0, n_init=3).fit(X)
    g1 = GaussianMixture(1, random_state=0).fit(X)
    mu, sd = g2.means_.ravel(), np.sqrt(g2.covariances_.ravel())
    hi, lo = int(np.argmax(mu)), int(np.argmin(mu))
    grid = np.linspace(mu[lo], mu[hi], 2001)
    post = g2.predict_proba(grid[:, None])[:, hi]
    t = float(grid[np.argmin(np.abs(post - 0.5))])
    D = float(math.sqrt(2) * abs(mu[hi] - mu[lo]) / math.sqrt(sd[hi] ** 2 + sd[lo] ** 2))
    return t, dict(means=mu.tolist(), sds=sd.tolist(), weights=g2.weights_.tolist(), ashman_d=D,
                   bic_gain=float(g1.bic(X) - g2.bic(X)), model=g2, hi=hi)


def otsu_threshold(x):
    from skimage.filters import threshold_otsu

    x = x[np.isfinite(x)]
    return (float(threshold_otsu(x)), {}) if len(x) >= 10 and x.max() > x.min() else (None, {})


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100 * max(0, c - h), 100 * min(1, c + h))


def cmd_classify(a):
    import pandas as pd

    out = Path(a.out)
    params = json.loads((out / "params.json").read_text())
    cells = pd.read_csv(out / "candidates.csv")
    null = pd.read_csv(out / "null.csv")
    names, ref = params["channels"], params["reference"]
    markers = [n for n in names if n != ref]
    ks = {n: float(v) for n, v in _named(a.k, "--k").items()}
    manual = {n: float(v) for n, v in _named(a.threshold, "--threshold").items()}
    methods = {n: v for n, v in _named(a.method, "--method").items()}
    calibrated = {}
    cal_path = out / "calibration.json"
    if cal_path.exists() and not a.ignore_calibration:
        cal = json.loads(cal_path.read_text())
        if cal.get("score") != a.score:
            log.warning("calibration.json was made with --score %s, not %s: not used", cal.get("score"), a.score)
        else:
            calibrated = {ch: c["threshold_log"] for ch, c in cal["thresholds"].items() if ch not in manual}
    for n in [*ks, *manual, *methods]:
        if n not in names:
            raise SystemExit(f"unknown channel {n} (channels: {', '.join(names)})")
    warnings_, report = [], {}
    if len(cells) == 0:
        raise SystemExit("no candidate nuclei were detected")

    def decide(ch, x, population, null_x):
        method = methods.get(ch, a.default_method)
        if method not in METHODS:
            raise SystemExit(f"--method {ch}={method}: choose from {', '.join(METHODS)}")
        t_null, info_null = null_threshold(null_x, ks.get(ch, a.default_k),
                                           a.min_fold if a.score == "ratio" else None)
        t_gmm, info_gmm = gmm_threshold(x[population])
        t_otsu, _ = otsu_threshold(x[population])
        ts = {"null": t_null, "gmm": t_gmm, "otsu": t_otsu}
        if ch in manual:
            t, chosen = (math.log(manual[ch]) if a.score == "ratio" else math.log1p(manual[ch])), "manual"
        elif ch in calibrated:
            t, chosen = calibrated[ch], "calibrated"
        else:
            t, chosen = ts[method], method
        if t is None:
            for alt in METHODS:
                if ts[alt] is not None:
                    warnings_.append(f"{ch}: the {method} threshold could not be set; used {alt}")
                    t, chosen = ts[alt], alt
                    break
        if t is None:
            raise SystemExit(f"{ch}: no threshold could be set (too few cells?): pass --threshold {ch}=VALUE")
        pos = x > t
        n_pop = int(population.sum())
        alt_calls = {}
        for m, tm in ts.items():
            if tm is not None:
                alt_calls[m] = dict(threshold_log=tm, threshold=_unlog(tm, a.score),
                                    pct_positive=100 * float((x[population] > tm).mean()) if n_pop else None,
                                    pct_calls_changed=100 * float(((x > tm) != pos)[population].mean()) if n_pop else None)
        disagree = [m for m, v in alt_calls.items() if m != chosen and (v["pct_calls_changed"] or 0) > a.disagree_pct]
        if disagree:
            warnings_.append(f"{ch}: the {', '.join(disagree)} threshold(s) would change more than "
                             f"{a.disagree_pct:g}% of the calls: the threshold is uncertain, check the review")
        if info_gmm and info_gmm["ashman_d"] < 2:
            warnings_.append(f"{ch}: the contrast is not clearly bimodal (Ashman D = {info_gmm['ashman_d']:.2f} < 2)")
        p = None
        if info_gmm.get("model") is not None:
            p = info_gmm["model"].predict_proba(np.nan_to_num(x)[:, None])[:, info_gmm["hi"]]
        gm_public = {k: v for k, v in info_gmm.items() if k not in ("model", "hi")}
        report[ch] = dict(method=chosen, threshold_log=t, threshold=_unlog(t, a.score), population=n_pop,
                          null=info_null, gmm=gm_public, methods=alt_calls)
        return pos, p

    ref_x = score(cells, ref, a.score)
    cells[f"{ref}_score"] = np.exp(ref_x) if a.score == "ratio" else np.expm1(ref_x)
    everyone = np.ones(len(cells), bool)
    edu, _ = decide(ref, ref_x, everyone, score(null, ref, a.score) if len(null) else np.zeros(0))
    cells[f"{ref}_pos"] = edu
    for m in markers:
        x = score(cells, m, a.score)
        cells[f"{m}_score"] = np.exp(x) if a.score == "ratio" else np.expm1(x)
        pos, p = decide(m, x, edu, score(null, m, a.score) if len(null) else np.zeros(0))
        cells[f"{m}_pos"] = pos
        if p is not None:
            cells[f"{m}_p_gmm"] = p
    cells["class"] = [
        (f"{ref}+ " + " ".join(f"{m}{'+' if cells.at[i, f'{m}_pos'] else '-'}" for m in markers)) if e else f"{ref}-"
        for i, e in zip(cells.index, edu)]

    # summary
    pos_cells = cells[edu]
    n = len(pos_cells)
    counts = {}
    for combo in itertools.product([True, False], repeat=len(markers)):
        label = f"{ref}+ " + " ".join(f"{m}{'+' if s else '-'}" for m, s in zip(markers, combo))
        k = int((pos_cells["class"] == label).sum())
        counts[label] = dict(n=k, pct_of_ref=100 * k / n if n else None, ci95=wilson(k, n))
    per_marker = {}
    for m in markers:
        k = int(pos_cells[f"{m}_pos"].sum())
        per_marker[m] = dict(n=k, pct_of_ref=100 * k / n if n else None, ci95=wilson(k, n))
        # depth drift: % positive in Z thirds
        if n >= 90:
            calls = pos_cells.sort_values("z_um")[f"{m}_pos"].to_numpy()
            pct = [100 * float(t.mean()) for t in np.array_split(calls, 3)]
            per_marker[m]["pct_by_depth_third"] = pct
            if max(pct) - min(pct) > a.depth_drift_pct:
                warnings_.append(f"{m}: % positive changes with depth ({', '.join(f'{v:.0f}' for v in pct)}% "
                                 "in Z thirds): check for depth attenuation or a real regional difference")
        # bleed-through: does the reference predict the marker in marker-negative cells?
        neg = pos_cells[~pos_cells[f"{m}_pos"]]
        if len(neg) >= 30:
            from scipy.stats import spearmanr

            sr = spearmanr(neg[f"{ref}_score"], neg[f"{m}_score"])
            rho, pval = float(sr.statistic), float(sr.pvalue)
            per_marker[m]["spearman_ref_vs_marker_in_negatives"] = dict(rho=rho, p=pval, n=int(len(neg)))
            if rho > a.bleed_rho and pval < 0.01:
                warnings_.append(f"{m}: in {m}-negative cells the {m} signal rises with {ref} (Spearman "
                                 f"{rho:.2f}): possible bleed-through from {ref}; check single cells by eye")
    if len(markers) > 1:
        for m in markers:
            col = f"{m}_p_gmm"
            if col in cells:
                amb = int(((pos_cells[col] > 0.2) & (pos_cells[col] < 0.8)).sum())
                per_marker[m]["ambiguous_gmm_0.2_0.8"] = amb

    summary = dict(sample=a.sample or out.name, reference=ref, markers=markers, score=a.score,
                   n_candidates=int(len(cells)), n_ref_positive=n, classes=counts, per_marker=per_marker,
                   thresholds=report, warnings=warnings_, params=params,
                   calibrated=sorted(c for c, r in report.items() if r["method"] == "calibrated"),
                   note="No single-stain / no-primary controls: thresholds are set from the data. "
                        "Automatic thresholds are provisional; calibrate them on blinded manual calls "
                        "(review + calibrate) and report agreement on a separate blinded round.")
    cells.to_csv(out / "cells.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_json))
    plot_scores(out, cells, null, names, ref, a.score, report)

    print(f"{summary['sample']}: {len(cells)} candidates, {n} {ref}+")
    for label, c in counts.items():
        if c["n"] or n:
            print(f"  {label:<28} {c['n']:>7}  {c['pct_of_ref']:5.1f}% of {ref}+  (95% CI {c['ci95'][0]:.1f}-{c['ci95'][1]:.1f})")
    for ch, r in report.items():
        print(f"  threshold {ch}: {r['threshold']:.3f} ({r['method']})")
    for w in warnings_:
        print("  WARNING:", w)
    if any(r["method"] in METHODS for r in report.values()):
        print("  thresholds are automatic and provisional: calibrate them on blinded manual calls "
              f"(colabel-cells review --out {out}, then calibrate)")
    return summary


def _unlog(t, kind):
    return float(math.exp(t) if kind == "ratio" else math.expm1(t))


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def plot_scores(out, cells, null, names, ref, kind, report):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return
    fig, axes = plt.subplots(1, len(names), figsize=(4.5 * len(names), 3.6))
    edu = cells[f"{ref}_pos"].to_numpy()
    for ax, ch in zip(np.atleast_1d(axes), names):
        x = score(cells, ch, kind)
        pop = np.ones(len(cells), bool) if ch == ref else edu
        bins = np.linspace(np.nanmin(x) if len(x) else 0, np.nanmax(x) if len(x) else 1, 80)
        if len(null):
            ax.hist(score(null, ch, kind), bins=bins, density=True, alpha=0.4, color="gray", label="random tissue (null)")
        ax.hist(x[pop], bins=bins, density=True, alpha=0.6, color="C0",
                label="candidates" if ch == ref else f"{ref}+ cells")
        r = report.get(ch, {})
        for m, v in r.get("methods", {}).items():
            ax.axvline(v["threshold_log"], ls="--" if m != r["method"] else "-", lw=1.5 if m == r["method"] else 1,
                       color={"null": "k", "gmm": "C3", "otsu": "C2"}[m], label=f"{m} threshold")
        if r.get("method") in ("manual", "calibrated"):
            ax.axvline(r["threshold_log"], color="m", lw=1.5, label=f"{r['method']} threshold")
        ax.set_title(ch)
        ax.set_xlabel("log(sphere / background)" if kind == "ratio" else "log1p(net)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(out) / "scores.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# review / agreement / view / combine
# --------------------------------------------------------------------------------------
def _sheet_paths(out, name):
    return Path(out) / f"{name}.csv", Path(out) / f"{name}_key.csv"


def cmd_review(a):
    import pandas as pd

    out = Path(a.out)
    cells = pd.read_csv(out / "cells.csv")
    params = json.loads((out / "params.json").read_text())
    sheet_path, key_path = _sheet_paths(out, a.name)
    if sheet_path.exists() and not a.force:
        raise SystemExit(f"{sheet_path} exists (it may hold your scores): pass --force to replace it, "
                         "or --name for a new round")
    # cells of other rounds are never drawn again, so a validation round is independent
    seen = set()
    for k in out.glob("*_key.csv"):
        if k != key_path:
            seen |= set(pd.read_csv(k)["cell_id"])
    cells = cells[~cells["cell_id"].isin(seen)]
    rng = np.random.default_rng(a.seed)
    groups = list(cells.groupby("class").groups.items())
    per = max(1, a.n // max(1, len(groups)))
    picked = []
    for _, idx in groups:  # every provisional class, so both sides of each threshold are scored
        idx = np.asarray(idx)
        picked.extend(rng.choice(idx, min(per, len(idx)), replace=False))
    rest = np.setdiff1d(cells.index.to_numpy(), picked)
    if len(picked) < a.n and len(rest):
        picked.extend(rng.choice(rest, min(a.n - len(picked), len(rest)), replace=False))
    picked = rng.permutation(np.asarray(picked, int))
    rev = cells.loc[picked, ["cell_id", "z_um", "y_um", "x_um"]].reset_index(drop=True)
    rev.insert(0, "review_id", np.arange(1, len(rev) + 1))
    sheet = rev.drop(columns="cell_id")
    for ch in params["channels"]:
        sheet[ch] = ""  # 1 = positive, 0 = negative, blank = can't tell / not a nucleus
    sheet["notes"] = ""
    sheet.to_csv(sheet_path, index=False)
    rev[["review_id", "cell_id"]].to_csv(key_path, index=False)
    print(f"{len(sheet)} cells to score -> {sheet_path} (classes hidden; the key is {key_path.name})")
    print(f"open them with: colabel-cells view --out {out} --review --name {a.name}")


def _scored(out, names, params):
    """Scored review rows of the given rounds, merged with the measurements and calls."""
    import pandas as pd

    frames = []
    for name in names:
        sheet_path, key_path = _sheet_paths(out, name)
        if not sheet_path.exists():
            raise SystemExit(f"no {sheet_path}: run colabel-cells review --name {name} first")
        sheet = pd.read_csv(sheet_path).drop(columns=["z_um", "y_um", "x_um"], errors="ignore")
        sheet = sheet.rename(columns={ch: f"manual_{ch}" for ch in params["channels"]})
        frames.append(sheet.merge(pd.read_csv(key_path), on="review_id").assign(round=name))
    df = pd.concat(frames, ignore_index=True)
    return df.merge(pd.read_csv(Path(out) / "cells.csv"), on="cell_id")


def _rows(df, ch, ref, auto_ref):
    """Rows scored for `ch`; a marker counts only in cells you called reference-positive
    (and, for agreement, the method did too)."""
    import pandas as pd

    man = pd.to_numeric(df[f"manual_{ch}"], errors="coerce")
    use = man.isin([0, 1])
    if ch != ref:
        use &= pd.to_numeric(df[f"manual_{ref}"], errors="coerce") == 1
        if auto_ref:
            use &= df[f"{ref}_pos"].astype(bool)
    return use.to_numpy(), man.fillna(-1).astype(int).to_numpy()


def _kappa(m, auto):
    from sklearn.metrics import cohen_kappa_score

    return float(cohen_kappa_score(m, auto)) if len(set(m) | set(auto)) > 1 else float("nan")


def cmd_agreement(a):
    out = Path(a.out)
    params = json.loads((out / "params.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    ref = params["reference"]
    df = _scored(out, [a.name], params)
    res = {}
    for ch in params["channels"]:
        use, man = _rows(df, ch, ref, auto_ref=True)
        if use.sum() == 0:
            continue
        m, auto = man[use], df.loc[use, f"{ch}_pos"].astype(int).to_numpy()
        tp, tn = int(((m == 1) & (auto == 1)).sum()), int(((m == 0) & (auto == 0)).sum())
        fp, fn = int(((m == 0) & (auto == 1)).sum()), int(((m == 1) & (auto == 0)).sum())
        kappa = _kappa(m, auto)
        res[ch] = dict(n=int(use.sum()), agreement_pct=100 * (tp + tn) / len(m), kappa=kappa,
                       sensitivity=tp / (tp + fn) if tp + fn else None,
                       specificity=tn / (tn + fp) if tn + fp else None, tp=tp, tn=tn, fp=fp, fn=fn,
                       threshold_method=summary["thresholds"][ch]["method"])
        print(f"{ch:<8} n={len(m):<4} agreement {res[ch]['agreement_pct']:5.1f}%  kappa {kappa:.2f}  "
              f"sensitivity {_fmt(res[ch]['sensitivity'])}  specificity {_fmt(res[ch]['specificity'])}"
              f"  ({res[ch]['threshold_method']} threshold)")
    calibrated_on = set(json.loads((out / "calibration.json").read_text()).get("rounds", [])) \
        if (out / "calibration.json").exists() else set()
    if a.name in calibrated_on:
        print(f"note: the thresholds were calibrated on '{a.name}', so this agreement is optimistic: "
              "report the agreement on a separate round (colabel-cells review --name validation)")
    (out / f"agreement_{a.name}.json").write_text(json.dumps(res, indent=2))
    if not res:
        print(f"no scored cells: fill the channel columns of {a.name}.csv with 1 or 0")
    return res


def _best_threshold(x, m):
    """Threshold on x that agrees best with the manual calls m (max kappa; the middle of the
    best interval when several tie)."""
    xs = np.unique(x)
    if len(xs) < 2 or len(set(m)) < 2:
        return None, float("nan")
    cands = np.concatenate([[xs[0] - 1e-6], (xs[:-1] + xs[1:]) / 2, [xs[-1] + 1e-6]])
    ks = np.array([_kappa(m, (x > t).astype(int)) for t in cands])
    best = np.flatnonzero(ks >= np.nanmax(ks) - 1e-12)
    return float(np.median(cands[best])), float(np.nanmax(ks))


def cmd_calibrate(a):
    """Set each channel's threshold from your blinded calls, with a cross-validated kappa."""
    out = Path(a.out)
    params = json.loads((out / "params.json").read_text())
    kind = json.loads((out / "summary.json").read_text())["score"]
    ref = params["reference"]
    names = a.name or ["review"]
    df = _scored(out, names, params)
    rng = np.random.default_rng(0)
    cal = dict(score=kind, rounds=names, thresholds={})
    for ch in params["channels"]:
        use, man = _rows(df, ch, ref, auto_ref=False)
        x, m = score(df[use], ch, kind), man[use]
        if len(m) < 10 or len(set(m)) < 2:
            print(f"{ch}: needs at least 10 scored cells of both kinds (has {len(m)}, "
                  f"{int((m == 1).sum())} positive): not calibrated")
            continue
        t, k_fit = _best_threshold(x, m)
        # cross-validation: thresholds fitted without each fold, applied to it
        folds = np.array_split(rng.permutation(len(m)), min(a.folds, len(m)))
        pred = np.zeros(len(m), int)
        for f in folds:
            train = np.setdiff1d(np.arange(len(m)), f)
            tf, _ = _best_threshold(x[train], m[train])
            pred[f] = x[f] > (t if tf is None else tf)
        k_cv = _kappa(m, pred)
        cal["thresholds"][ch] = dict(threshold_log=t, threshold=_unlog(t, kind), kappa_fit=k_fit,
                                     kappa_cv=k_cv, n=int(len(m)), n_positive=int((m == 1).sum()))
        print(f"{ch:<8} threshold {_unlog(t, kind):.3f}  kappa {k_fit:.2f} (cross-validated {k_cv:.2f}), "
              f"from {len(m)} cells ({int((m == 1).sum())} positive)")
    (out / "calibration.json").write_text(json.dumps(cal, indent=2))
    print(f"-> {out / 'calibration.json'}; colabel-cells classify --out {out} now uses it")
    return cal


def _fmt(v):
    return "n/a" if v is None else f"{100 * v:.0f}%"


def cmd_view(a):
    import napari
    import pandas as pd

    out = Path(a.out)
    params = json.loads((out / "params.json").read_text())
    viewer = napari.Viewer()
    lux = _lux()
    vox0 = np.asarray(params["voxel_um_full_res"])
    vox = np.asarray(params["voxel_um"])
    for i, ch in enumerate(params["channels"]):
        data, kw, _ = lux.read_lux_h5(params["files"][ch], ("green", "magenta", "cyan", "yellow")[i % 4])
        kw.update(name=ch, scale=tuple(vox0), units=("µm",) * 3)
        off = params.get("offsets_vox", {}).get(ch)
        if off:
            kw["translate"] = tuple(-np.asarray(off) * vox)
        viewer.add_image(data, **kw)
    d = params["nucleus_diameter_um"]
    if a.review:
        sheet = pd.read_csv(_sheet_paths(out, a.name)[0])
        viewer.add_points(sheet[["z_um", "y_um", "x_um"]].to_numpy(), name="review", size=d, units=("µm",) * 3,
                          face_color="transparent", border_color="yellow", border_width=0.1,
                          features=sheet[["review_id"]],
                          text={"string": "{review_id}", "size": 12, "color": "yellow", "anchor": "upper_left"})
        print(f"step through the numbered cells; in {a.name}.csv enter 1 / 0 per channel (blank if unsure)")
    else:
        cells = pd.read_csv(out / "cells.csv")
        if not a.all:
            cells = cells[cells[f"{params['reference']}_pos"]]
        viewer.add_points(cells[["z_um", "y_um", "x_um"]].to_numpy(), name="cells", size=d, units=("µm",) * 3,
                          features=cells[["cell_id", "class"]], face_color="class", border_width=0, opacity=0.6)
    viewer.scale_bar.visible = True  # in µm: every layer carries µm units
    napari.run()


def cmd_combine(a):
    import pandas as pd

    rows = []
    for d in a.dirs:
        s = json.loads((Path(d) / "summary.json").read_text())
        row = dict(sample=s["sample"], n_candidates=s["n_candidates"], n_ref_positive=s["n_ref_positive"])
        for label, c in s["classes"].items():
            row[f"n {label}"], row[f"% {label}"] = c["n"], c["pct_of_ref"]
        for m, c in s["per_marker"].items():
            row[f"% {m}+"] = c["pct_of_ref"]
        for ch, t in s["thresholds"].items():
            row[f"threshold {ch}"] = t["threshold"]
            row[f"method {ch}"] = t["method"]
        for ag in sorted(Path(d).glob("agreement_*.json")):
            rnd = ag.stem[len("agreement_"):]
            for ch, r in json.loads(ag.read_text()).items():
                row[f"kappa {ch} ({rnd})"] = r["kappa"]
        row["warnings"] = " | ".join(s["warnings"])
        rows.append(row)
    pd.DataFrame(rows).to_csv(a.out_csv, index=False)
    print(f"{len(rows)} samples -> {a.out_csv}")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def _add_classify_args(p):
    p.add_argument("--score", choices=SCORES, default="ratio",
                   help="contrast: sphere mean / local background (default; cancels depth attenuation) "
                        "or sphere mean - local background")
    p.add_argument("--default-method", choices=METHODS, default="null",
                   help="threshold rule for every channel: null = mode + k lower-side SD of random tissue positions "
                        "(default), gmm = two-population mixture fit, otsu")
    p.add_argument("--method", action="append", metavar="CH=METHOD", help="threshold rule for one channel")
    p.add_argument("--default-k", type=float, default=4.0, help="k of the null rule (default 4)")
    p.add_argument("--k", action="append", metavar="CH=K", help="k of the null rule for one channel")
    p.add_argument("--min-fold", type=float, default=1.5,
                   help="null rule: a positive nucleus is also at least this many times brighter, relative "
                        "to its surroundings, than background is (default 1.5; ratio score only)")
    p.add_argument("--threshold", action="append", metavar="CH=VALUE",
                   help="fixed threshold for one channel, in contrast units (e.g. Sox9=1.5)")
    p.add_argument("--disagree-pct", type=float, default=10.0,
                   help="warn when another threshold rule would change more than this %% of the calls")
    p.add_argument("--depth-drift-pct", type=float, default=15.0)
    p.add_argument("--bleed-rho", type=float, default=0.3)
    p.add_argument("--sample", help="sample name in the summary (default: the output folder name)")
    p.add_argument("--ignore-calibration", action="store_true",
                   help="use the automatic thresholds even when OUT/calibration.json exists")


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="JSON file of option defaults")
    common.add_argument("-v", "--verbose", action="store_true")
    ap = argparse.ArgumentParser(prog="colabel-cells", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def detect_args(p):
        p.add_argument("--ref", metavar="NAME=FILE", help="reference channel, e.g. EdU=ch0.lux.h5")
        p.add_argument("--marker", action="append", metavar="NAME=FILE",
                       help="marker channel, e.g. Sox9=ch1.lux.h5 (repeat per marker)")
        p.add_argument("--out", help="output folder (one per sample)")
        p.add_argument("--level", default="0",
                       help="resolution: 0 = full (default), N = Nth pyramid level, or a name like Data_2_2_1")
        p.add_argument("--nucleus-diameter-um", type=float, default=8.0, help="typical nuclear diameter (µm)")
        p.add_argument("--voxel-size", type=float, nargs=3, metavar=("Z", "Y", "X"),
                       help="full-resolution voxel size in µm (default: from the file metadata)")
        p.add_argument("--sphere-frac", type=float, default=0.6, help="measurement sphere radius / nuclear radius")
        p.add_argument("--shell", type=float, nargs=2, default=[1.5, 2.5], metavar=("IN", "OUT"),
                       help="background shell radii / nuclear radius")
        p.add_argument("--min-snr", type=float, default=3.0,
                       help="candidate peaks: blob filter response above this many noise SDs")
        p.add_argument("--min-blobness", type=float, default=0.2,
                       help="Hessian test: 1 = round blob, 0 = edge or ridge; rejects the tissue surface "
                            "and fibres (lower for elongated nuclei)")
        p.add_argument("--offset", action="append", metavar="CH=DZ,DY,DX",
                       help="whole-voxel shift of a marker vs the reference (better: correct with shifter first)")
        p.add_argument("--block", type=int, nargs=3, default=[64, 512, 512], metavar=("Z", "Y", "X"))
        p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
        p.add_argument("--null-per-block", type=int, default=200, help="random tissue positions per block")
        p.add_argument("--no-tissue-mask", action="store_true", help="process every block")
        p.add_argument("--tissue-threshold-scale", type=float, default=1.0,
                       help="multiply the automatic tissue threshold (lower to keep dim tissue)")
        p.add_argument("--restart", action="store_true",
                       help="delete the blocks of an earlier run and redo them (needed to change detection "
                            "settings in the same --out)")

    p = sub.add_parser("run", parents=[common], help="detect + classify")
    detect_args(p)
    _add_classify_args(p)
    p = sub.add_parser("detect", parents=[common], help="detect and measure candidate nuclei only")
    detect_args(p)
    p = sub.add_parser("classify", parents=[common], help="(re)classify detected candidates")
    p.add_argument("--out", required=True)
    _add_classify_args(p)
    p = sub.add_parser("review", parents=[common], help="blinded sample of cells to score by eye")
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="review", help="review round: writes OUT/NAME.csv (default: review)")
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("calibrate", parents=[common], help="set the thresholds from your scored review round(s)")
    p.add_argument("--out", required=True)
    p.add_argument("--name", action="append", help="review round(s) to calibrate on (default: review)")
    p.add_argument("--folds", type=int, default=5)
    p = sub.add_parser("agreement", parents=[common], help="automated calls vs a scored review round")
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="review", help="review round (default: review)")
    p = sub.add_parser("view", parents=[common], help="open the channels and cells in napari")
    p.add_argument("--out", required=True)
    p.add_argument("--review", action="store_true", help="show the numbered, unclassified review cells")
    p.add_argument("--name", default="review", help="review round to show (default: review)")
    p.add_argument("--all", action="store_true", help="also show reference-negative candidates")
    p = sub.add_parser("combine", parents=[common], help="one summary row per sample")
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out", dest="out_csv", required=True)
    return ap


def main(argv=None):
    ap = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    if a.config:
        cfg = json.loads(Path(a.config).read_text())
        sp = ap._subparsers._group_actions[0].choices[a.cmd]
        sp.set_defaults(**{k.replace("-", "_"): v for k, v in cfg.items()})
        a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if a.cmd in ("run", "detect"):
        cmd_detect(a)
        if a.cmd == "run":
            cmd_classify(a)
    else:
        {"classify": cmd_classify, "review": cmd_review, "agreement": cmd_agreement, "calibrate": cmd_calibrate,
         "view": cmd_view, "combine": cmd_combine}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
