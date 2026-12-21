#!/usr/bin/env python3
"""
eval_blocks.py - test blocks for comparing 3D segmentation models on one stack.

Steps 4 and 6 of docs/EDU_MODEL_EVALUATION_PROTOCOL.md:

  place       choose block positions from make-mask's tissue and spot masks: a seeded random draw per
              density stratum, plus blocks you add by hand. Writes blocks.csv and a QC image.
  cut         write each block plus a margin, at each pyramid level, as an ImageJ TIFF with a JSON
              sidecar, and the bare block at full resolution for annotation. Checks that each stored
              coarser level lines up with full resolution.
  cut-labels  cut the blocks out of a whole-volume label image (segment-spots, the cluster) for scoring.
  norm        the sample's fixed low/high intensities, computed as CellposeAgent's plan.py --norm auto,
              stored in norm.json.

Levels: L0 is full resolution (dataset Data), L2 the 2x level (Data_2_2_2), L4 Data_4_4_4 and so on.
Block coordinates in blocks.csv are always L0 voxels, z y x.

Example:
  python scripts/eval_blocks.py place --input Cam_right_00000.lux.h5 \\
      --tissue-mask edu_eval/mask/tissue.tif --spot-mask edu_eval/mask/spots_900.tif \\
      --add tune:report:536,768,304:100,512,512 --seed 7 --out edu_eval/blocks.csv
  python scripts/eval_blocks.py cut --input Cam_right_00000.lux.h5 --blocks edu_eval/blocks.csv --out edu_eval
  python scripts/eval_blocks.py norm --input Cam_right_00000.lux.h5 --out edu_eval/norm.json
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cellpose_pipeline as cp  # noqa: E402  (shared helpers; imports only stdlib and numpy)

log = logging.getLogger("eval_blocks")

BLOCK_FIELDS = ["id", "role", "stratum", "density", "z0", "y0", "x0", "size_z", "size_y", "size_x",
                "tissue_frac", "spot_frac", "spot_objects", "source", "seed", "sample", "note", "minutes"]
DENSITY_STRATA = ("dense", "medium", "sparse")
MAX_COARSE_VOXELS = 100e6  # plan.py: the coarse level for mask and normalisation has at most this many voxels


# --------------------------------------------------------------------------------------
# files and levels
# --------------------------------------------------------------------------------------
def open_h5(path: Path):
    try:
        import hdf5plugin  # noqa: F401  (registers compression filters if installed)
    except ImportError:
        pass
    import h5py

    return h5py.File(path, "r")


def level_factor(name: str) -> int:
    """'L0' (full resolution) -> 1, 'L2' -> 2, 'L4' -> 4."""
    m = re.fullmatch(r"L(\d+)", name)
    if not m:
        raise SystemExit(f"levels are named L0 (full resolution), L2, L4 ... or by dataset; got {name!r}")
    return max(1, int(m.group(1)))


def h5_levels(h5) -> list[dict]:
    """The pyramid of a Luxendo file, finest first: name, factor (z, y, x) and shape of each level.

    Luxendo names the levels Data_W_H_D: downsampled W times in x, H times in y and D times in z
    (napari_cellposesam._luxendo), so Data_2_2_1 keeps every plane.
    """
    levels = []
    for name in h5:
        m = re.fullmatch(r"Data(?:_(\d+)_(\d+)_(\d+))?", name)
        if not m or getattr(h5[name], "ndim", 0) != 3:
            continue
        f = (int(m.group(3)), int(m.group(2)), int(m.group(1))) if m.group(1) else (1, 1, 1)
        levels.append({"name": name, "factor": f, "shape": tuple(int(n) for n in h5[name].shape)})
    if not levels:
        raise SystemExit(f"{h5.filename} has no Data / Data_W_H_D datasets")
    return sorted(levels, key=lambda d: -int(np.prod(d["shape"])))


def find_level(levels: list[dict], label: str) -> dict:
    """A level by dataset name, or by L<f>: the level downsampled f times on every axis, else the first one
    downsampled f times in y."""
    for d in levels:
        if d["name"] == label:
            return d
    f = level_factor(label)
    for d in levels:
        if d["factor"] == (f, f, f):
            return d
    for d in levels:
        if d["factor"][1] == f:
            return d
    raise SystemExit(f"no {label} in the file: it has " + ", ".join(d["name"] for d in levels))


def voxel_size_um(h5, override=None) -> tuple:
    """(z, y, x) voxel size of Data in um: --voxel-um, else the Luxendo metadata, else Data's element_size_um."""
    if override:
        return tuple(float(v) for v in override)
    vs = cp._luxendo_voxel_size(h5)
    attr = h5["Data"].attrs.get("element_size_um") if "Data" in h5 else None
    if attr is not None:
        attr = tuple(float(v) for v in attr)
        if vs is None:
            vs = attr
        elif not np.allclose(vs, attr, rtol=1e-3):
            log.warning("voxel size differs: metadata %s, element_size_um %s; using the metadata", vs, attr)
    if vs is None:
        raise SystemExit("the file records no voxel size; pass --voxel-um Z Y X")
    return tuple(vs)


def sample_name(path) -> str:
    name = Path(path).name
    for suffix in (".lux.h5", ".h5", ".hdf5", ".zarr", ".tiff", ".tif"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return Path(path).stem


def read_blocks(path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["origin"] = np.array([int(r["z0"]), int(r["y0"]), int(r["x0"])])
        r["size"] = np.array([int(r["size_z"]), int(r["size_y"]), int(r["size_x"])])
    return rows


def write_blocks(path: Path, rows: list[dict]) -> None:
    cp.write_csv(path, [{k: r.get(k, "") for k in BLOCK_FIELDS} for r in rows], BLOCK_FIELDS)


def write_block_tif(path: Path, data: np.ndarray, voxel_um) -> None:
    """An ImageJ hyperstack TIFF that records the voxel size (Fiji and tifffile read it back)."""
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    vz, vy, vx = (float(v) for v in voxel_um)
    if data.dtype in (np.uint8, np.uint16, np.float32):
        tifffile.imwrite(path, data, imagej=True, resolution=(1 / vx, 1 / vy),
                         metadata={"spacing": vz, "unit": "um", "axes": "ZYX"})
    else:
        tifffile.imwrite(path, data, resolution=(1 / vx, 1 / vy), compression="zlib")


# --------------------------------------------------------------------------------------
# place
# --------------------------------------------------------------------------------------
def mask_params(path: Path) -> dict:
    """make-mask's <out>_params.json; with several --spots thresholds the masks are <out>_<threshold>.tif."""
    candidates = [path.with_name(path.stem + "_params.json")]
    m = re.fullmatch(r"(.+)_[-+0-9.eE]+", path.stem)
    if m:
        candidates.append(path.with_name(m.group(1) + "_params.json"))
    for c in candidates:
        if c.exists():
            return json.loads(c.read_text())
    return {}


def read_mask(path: Path, full_shape) -> tuple[np.ndarray, np.ndarray, dict]:
    """A make-mask TIFF as bool, the L0 voxels per mask voxel (z, y, x), and its parameters."""
    import tifffile

    mask = np.asarray(tifffile.imread(path)) > 0
    if mask.ndim != 3:
        raise SystemExit(f"{path} is not a 3D mask (shape {mask.shape})")
    params = mask_params(path)
    if params.get("mode") == "spots" and params.get("pool"):
        scale = np.array(params["pool"], float)  # spot masks pool fixed boxes: ceil(n / pool) cells
    else:
        scale = np.array(full_shape, float) / np.array(mask.shape, float)
    return mask, scale, params


def integral_image(mask: np.ndarray) -> np.ndarray:
    s = np.zeros(tuple(n + 1 for n in mask.shape), np.int64)
    s[1:, 1:, 1:] = mask.astype(np.int64).cumsum(0).cumsum(1).cumsum(2)
    return s


def box_fraction(S: np.ndarray, scale, origins: np.ndarray, size) -> np.ndarray:
    """The fraction of mask voxels in each L0 box (origins: n x 3), from the mask's integral image S.

    A box covers every mask voxel it touches, so a box is only 'all tissue' if no touched voxel is outside.
    """
    grid = np.array(S.shape) - 1
    lo = np.floor(origins / scale).astype(int)
    hi = np.ceil((origins + np.asarray(size)) / scale).astype(int)
    lo = np.clip(lo, 0, grid - 1)
    hi = np.clip(np.maximum(hi, lo + 1), 1, grid)
    z0, y0, x0 = lo.T
    z1, y1, x1 = hi.T
    total = (S[z1, y1, x1] - S[z0, y1, x1] - S[z1, y0, x1] - S[z1, y1, x0]
             + S[z0, y0, x1] + S[z0, y1, x0] + S[z1, y0, x0] - S[z0, y0, x0])
    return total / np.prod(hi - lo, axis=1)


def lattice(full_shape, size, stride, align: int) -> np.ndarray:
    """Candidate block origins: multiples of `align`, `stride` apart, with the block inside the volume."""
    axes = []
    for n, s, st in zip(full_shape, size, stride):
        if s > n:
            raise SystemExit(f"a block of {tuple(size)} does not fit in the volume {tuple(full_shape)}")
        st = max(align, int(st) // align * align)
        axes.append(np.arange(0, n - s + 1, st))
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def classify_density(tissue_frac, spot_frac, min_tissue: float, cuts=None):
    """outside / empty / sparse / medium / dense: thirds of the spot fraction among tissue blocks with spots."""
    tissue_frac, spot_frac = np.asarray(tissue_frac), np.asarray(spot_frac)
    inside = tissue_frac >= min_tissue
    with_spots = inside & (spot_frac > 0)
    if cuts is None:
        cuts = tuple(np.quantile(spot_frac[with_spots], [1 / 3, 2 / 3])) if with_spots.any() else (0.0, 0.0)
    out = np.full(spot_frac.shape, "outside", dtype=object)
    out[inside] = "empty"
    out[with_spots & (spot_frac <= cuts[0])] = "sparse"
    out[with_spots & (spot_frac > cuts[0]) & (spot_frac <= cuts[1])] = "medium"
    out[with_spots & (spot_frac > cuts[1])] = "dense"
    return out, cuts


def too_close(origin, size, chosen: list[dict], gap) -> bool:
    """Whether a box comes closer than `gap` (z y x) to a chosen box along every axis, i.e. they would overlap
    once both are grown by the gap."""
    for c in chosen:
        if all(origin[i] < c["origin"][i] + c["size"][i] + gap[i] and c["origin"][i] < origin[i] + size[i] + gap[i]
               for i in range(3)):
            return True
    return False


def parse_add(text: str, default_size, align: int) -> dict:
    """ROLE:STRATUM:Z,Y,X[:SZ,SY,SX], e.g. test:hard:400,1024,256 or tune:report:536,768,304:100,512,512."""
    parts = text.split(":")
    if len(parts) not in (3, 4):
        raise SystemExit(f"--add takes ROLE:STRATUM:Z,Y,X[:SZ,SY,SX], got {text!r}")
    role, stratum = parts[0].strip(), parts[1].strip()
    if role not in ("test", "tune", "train"):
        raise SystemExit(f"--add: role must be test, tune or train, got {role!r}")
    try:
        origin = np.array([int(v) for v in parts[2].split(",")])
        size = np.array([int(v) for v in parts[3].split(",")]) if len(parts) == 4 else np.array(default_size)
    except ValueError:
        raise SystemExit(f"--add: coordinates must be integers, got {text!r}") from None
    if origin.shape != (3,) or size.shape != (3,):
        raise SystemExit(f"--add: give three coordinates and three sizes (z,y,x), got {text!r}")
    if np.any(origin % align):
        log.warning("--add %s: origin is not a multiple of %d, so it does not fall on whole voxels of every "
                    "coarser level", text, align)
    return {"role": role, "stratum": stratum or "manual", "origin": origin, "size": size, "source": "manual"}


def count_spot_objects(spot_labels: np.ndarray, scale, origin, size) -> int:
    lo = np.clip(np.floor(np.asarray(origin) / scale).astype(int), 0, np.array(spot_labels.shape) - 1)
    hi = np.clip(np.ceil((np.asarray(origin) + size) / scale).astype(int), lo + 1, spot_labels.shape)
    sub = spot_labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    return int(np.count_nonzero(np.unique(sub)))


def save_place_qc(path: Path, tissue, t_scale, spots, s_scale, blocks, full_shape) -> None:
    """Maximum projections of the tissue (grey) and spot (colour) masks, with every block outlined."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure  # no pyplot: leaves the process's matplotlib backend alone
    from matplotlib.patches import Rectangle

    colors = {"test": "cyan", "tune": "yellow", "train": "lime"}
    fig = Figure(figsize=(18, 6.5))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    views = [(0, 1, 2, "Z projection (YX)"), (1, 0, 2, "Y projection (ZX)"), (2, 0, 1, "X projection (ZY)")]
    for ax, (axis, r, c, title) in zip(axes, views):
        tp = tissue.max(axis=axis)
        sp = spots.max(axis=axis)
        ax.imshow(tp, cmap="gray", vmin=0, vmax=2, interpolation="nearest", aspect="auto",
                  extent=(0, tp.shape[1] * t_scale[c], tp.shape[0] * t_scale[r], 0))
        ax.imshow(np.ma.masked_where(sp == 0, sp), cmap="autumn", alpha=0.8, interpolation="nearest", aspect="auto",
                  extent=(0, sp.shape[1] * s_scale[c], sp.shape[0] * s_scale[r], 0))
        for b in blocks:
            col = colors.get(b["role"], "white")
            ax.add_patch(Rectangle((b["origin"][c], b["origin"][r]), b["size"][c], b["size"][r],
                                   fill=False, edgecolor=col, linewidth=1.2))
            ax.text(b["origin"][c], b["origin"][r], b["id"], color=col, fontsize=7, va="bottom")
        ax.set_xlim(0, full_shape[c])
        ax.set_ylim(full_shape[r], 0)
        ax.set_title(title + "  (L0 voxels)")
    fig.suptitle("blocks: test cyan, tuning yellow, training green; spot mask in colour over the tissue mask")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def cmd_place(a):
    cp.require(a, "tissue_mask", "spot_mask", "out")
    from scipy import ndimage as ndi

    out = Path(a.out)
    existing = []
    if out.exists():
        if a.append:
            existing = read_blocks(out)
        elif not a.overwrite:
            raise SystemExit(f"{out} exists. Blocks are frozen once written: pass --append to add blocks "
                             "(e.g. from a second sample) or --overwrite to start again")
    size = np.array(a.block)
    gap = np.array(a.gap)
    align = int(a.align)
    if np.any(size % align):
        log.warning("block size %s is not a multiple of --align %d", size.tolist(), align)

    full_shape = None
    if a.input:
        with open_h5(Path(a.input)) as h5:
            full_shape = tuple(int(n) for n in h5["Data"].shape)
    tissue_params = mask_params(Path(a.tissue_mask))
    if full_shape is None:
        if not tissue_params.get("full_shape"):
            raise SystemExit("pass --input: the tissue mask's _params.json does not give the volume's shape")
        full_shape = tuple(int(n) for n in tissue_params["full_shape"])
    elif tissue_params.get("full_shape") and tuple(tissue_params["full_shape"]) != full_shape:
        log.warning("the tissue mask was made for a volume of %s, but %s is %s",
                    tuple(tissue_params["full_shape"]), a.input, full_shape)
    sample = a.sample or (sample_name(a.input) if a.input else "sample")

    tissue, t_scale, _ = read_mask(Path(a.tissue_mask), full_shape)
    spots, s_scale, s_params = read_mask(Path(a.spot_mask), full_shape)
    if s_params and s_params.get("mode") != "spots":
        log.warning("%s was not made with make-mask --spots", a.spot_mask)
    log.info("volume %s (L0); tissue mask %s, %.2f L0 voxels per mask voxel; spot mask %s, %s per mask voxel",
             full_shape, tissue.shape, float(np.mean(t_scale)), spots.shape, s_scale.tolist())

    St, Ss = integral_image(tissue), integral_image(spots)
    stride = np.array(a.stride) if a.stride else np.maximum(size // np.array([2, 4, 4]), align)
    cands = lattice(full_shape, size, stride, align)
    t_frac = box_fraction(St, t_scale, cands, size)
    s_frac = box_fraction(Ss, s_scale, cands, size)
    density, cuts = classify_density(t_frac, s_frac, a.min_tissue)
    counts = {k: int((density == k).sum()) for k in ("outside", "empty") + DENSITY_STRATA}
    log.info("%d candidate positions (stride %s): %s; spot-fraction thirds at %.4f and %.4f",
             len(cands), stride.tolist(), ", ".join(f"{k} {v}" for k, v in counts.items()), *cuts)
    spot_labels, n_spots = ndi.label(spots, structure=np.ones((3, 3, 3)))

    def describe(b):
        o, s = b["origin"][None], b["size"]
        tf = float(box_fraction(St, t_scale, o, s)[0])
        sf = float(box_fraction(Ss, s_scale, o, s)[0])
        b.update(tissue_frac=round(tf, 3), spot_frac=round(sf, 5),
                 density=str(classify_density([tf], [sf], a.min_tissue, cuts)[0][0]),
                 spot_objects=count_spot_objects(spot_labels, s_scale, b["origin"], s))
        return b

    chosen = [dict(b) for b in existing if b.get("sample") == sample]  # other samples' blocks are elsewhere
    new = []
    for text in a.add or []:
        b = describe(parse_add(text, size, align))
        if np.any(b["origin"] < 0) or np.any(b["origin"] + b["size"] > np.array(full_shape)):
            raise SystemExit(f"--add {text}: the block reaches outside the volume {full_shape}")
        if too_close(b["origin"], b["size"], chosen, gap):
            log.warning("--add %s comes closer than --gap to another block", text)
        chosen.append(b)
        new.append(b)

    rng = np.random.default_rng(a.seed)

    def draw(role, stratum, n):
        picked = 0
        for i in rng.permutation(np.flatnonzero(density == stratum)):
            if picked == n:
                break
            if too_close(cands[i], size, chosen, gap):
                continue
            b = describe({"role": role, "stratum": stratum, "origin": cands[i].copy(), "size": size.copy(),
                          "source": "random"})
            chosen.append(b)
            new.append(b)
            picked += 1
        if picked < n:
            log.warning("only %d of %d %s %s blocks fit (candidates: %d); lower --gap or --min-tissue, or add "
                        "blocks by hand", picked, n, role, stratum, int((density == stratum).sum()))

    for stratum, n in (("dense", a.n_dense), ("medium", a.n_medium), ("sparse", a.n_sparse), ("empty", a.n_empty)):
        draw("test", stratum, n)
    n_tune = max(0, a.n_tune - sum(b["role"] == "tune" for b in new))
    for k in range(n_tune):  # spread the tuning blocks over the density strata
        draw("tune", DENSITY_STRATA[k % 3], 1)

    prefix = {"test": "B", "tune": "T", "train": "R"}
    used = {r["id"] for r in existing}
    for b in new:
        k = 1
        while f"{prefix[b['role']]}{k:02d}" in used:
            k += 1
        b["id"] = f"{prefix[b['role']]}{k:02d}"
        used.add(b["id"])
        b.update(seed=a.seed, sample=sample, note="", minutes="")
        b["z0"], b["y0"], b["x0"] = (int(v) for v in b["origin"])
        b["size_z"], b["size_y"], b["size_x"] = (int(v) for v in b["size"])

    write_blocks(out, existing + new)
    for b in new:
        log.info("%s %-5s %-7s %-7s origin %s size %s: tissue %.2f, spots %.4f, ~%d spot objects", b["id"], b["role"],
                 b["stratum"], b["density"], b["origin"].tolist(), b["size"].tolist(), b["tissue_frac"],
                 b["spot_frac"], b["spot_objects"])
    for stratum in sorted({b["stratum"] for b in new if b["role"] == "test"}):
        n = sum(b["spot_objects"] for b in new if b["role"] == "test" and b["stratum"] == stratum)
        log.info("test %-7s ~%d spot objects in total (a rough count: merged neighbours count once, dim nuclei "
                 "not at all)", stratum, n)
    log.info("the protocol asks for >= 50 annotated nuclei per density stratum and >= 300 over all test blocks; "
             "add a block (--append --n-...) where the preview falls short")
    cp.write_json(out.with_name(out.stem + "_place_params.json"), {
        **cp.params(a), "full_shape": full_shape, "tissue_scale": t_scale.tolist(), "spot_scale": s_scale.tolist(),
        "stride": stride.tolist(), "n_candidates": len(cands), "candidates": counts,
        "spot_fraction_thirds": [float(c) for c in cuts], "n_spot_objects_volume": int(n_spots),
        "env": cp.environment_info()})
    try:
        qc = out.with_name(out.stem + "_qc.png")
        save_place_qc(qc, tissue, t_scale, spots, s_scale, chosen, full_shape)
        log.info("wrote %s and %s", out, qc.name)
    except ImportError:
        log.info("wrote %s (no QC image: matplotlib is not installed)", out)


# --------------------------------------------------------------------------------------
# cut
# --------------------------------------------------------------------------------------
def block_geometry(origin, size, margin_l0, factor, level_shape) -> dict:
    """Where a block and its margin lie at one level (all z y x, in that level's voxels)."""
    f = np.array(factor)
    origin, size, margin_l0 = np.asarray(origin), np.asarray(size), np.asarray(margin_l0)
    exact = not (np.any(origin % f) or np.any(size % f) or np.any(margin_l0 % f))
    inner_lo = origin // f
    inner_hi = -(-(origin + size) // f)
    pad_lo = np.maximum((origin - margin_l0) // f, 0)
    pad_hi = np.minimum(-(-(origin + size + margin_l0) // f), level_shape)
    inner_hi = np.minimum(inner_hi, level_shape)
    return {"padded_origin": pad_lo.tolist(), "padded_shape": (pad_hi - pad_lo).tolist(),
            "inner_offset": (inner_lo - pad_lo).tolist(), "inner_shape": (inner_hi - inner_lo).tolist(),
            "inner_origin": inner_lo.tolist(), "exact": bool(exact)}


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def alignment_check(l0: np.ndarray, coarse: np.ndarray, factor) -> dict:
    """Compare the L0 block, averaged over factor-sized bins, with the stored coarser level, for shifts of
    -1, 0 and +1 coarse voxels per axis. Both arrays must start at the same L0 position."""
    f = tuple(int(v) for v in factor)
    n = [s // k for s, k in zip(l0.shape, f)]
    ds = l0[:n[0] * f[0], :n[1] * f[1], :n[2] * f[2]].astype(np.float32)
    ds = ds.reshape(n[0], f[0], n[1], f[1], n[2], f[2]).mean(axis=(1, 3, 5))
    m = np.minimum(ds.shape, coarse.shape)
    if np.any(m < 4):
        return {"status": "too small to check"}
    ds = ds[:m[0], :m[1], :m[2]]
    lev = coarse[:m[0], :m[1], :m[2]].astype(np.float32)
    core = ds[1:-1, 1:-1, 1:-1]
    scores = {}
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                win = lev[1 + dz:m[0] - 1 + dz, 1 + dy:m[1] - 1 + dy, 1 + dx:m[2] - 1 + dx]
                scores[(dz, dy, dx)] = pearson(core, win)
    best = max(scores, key=lambda k: -np.inf if np.isnan(scores[k]) else scores[k])
    r0 = scores[(0, 0, 0)]
    aligned = best == (0, 0, 0) or not (scores[best] - r0 > 0.01)
    return {"status": "ok" if aligned else "shifted", "r_at_zero_shift": round(r0, 4), "best_shift": list(best),
            "r_best": round(scores[best], 4),
            "mean_ratio": round(float(lev.mean() / ds.mean()), 4) if ds.mean() else None}


def cmd_cut(a):
    cp.require(a, "input", "blocks", "out")
    src, out = Path(a.input), Path(a.out)
    sample = a.sample or sample_name(src)
    rows = read_blocks(a.blocks)
    if a.ids:
        rows = [r for r in rows if r["id"] in set(a.ids)]
    skipped = [r["id"] for r in rows if r.get("sample") and r["sample"] != sample]
    rows = [r for r in rows if not r.get("sample") or r["sample"] == sample]
    if skipped:
        log.info("skipping %d blocks of other samples (%s); pass --sample to cut them from their own file",
                 len(skipped), ", ".join(skipped))
    if not rows:
        raise SystemExit(f"no blocks of sample {sample!r} in {a.blocks}")
    margin = np.array(a.margin)
    report = {"input": str(src), "sample": sample, "margin_l0": margin.tolist(), "levels": a.levels, "blocks": {}}
    with open_h5(src) as h5:
        levels = h5_levels(h5)
        vox = np.array(voxel_size_um(h5, a.voxel_um))
        full = find_level(levels, "L0")
        chosen = [(lab, find_level(levels, lab)) for lab in a.levels]
        log.info("%s: %s, voxel %s um; cutting %d blocks at %s with a margin of %s L0 voxels", src.name,
                 full["shape"], vox.tolist(), len(rows), ", ".join(f"{lab} ({d['name']})" for lab, d in chosen),
                 margin.tolist())
        for r in rows:
            bid, origin, size = r["id"], r["origin"], r["size"]
            if np.any(origin < 0) or np.any(origin + size > np.array(full["shape"])):
                raise SystemExit(f"block {bid} reaches outside the volume {full['shape']}")
            entry = report["blocks"].setdefault(bid, {})
            cut = {}
            for lab, lev in chosen:
                geo = block_geometry(origin, size, margin, lev["factor"], np.array(lev["shape"]))
                if not geo["exact"]:
                    log.warning("%s at %s: origin, size or margin is not a multiple of %s, so the block is rounded "
                                "outwards to whole voxels", bid, lab, lev["factor"])
                lo, shp = np.array(geo["padded_origin"]), np.array(geo["padded_shape"])
                data = np.asarray(h5[lev["name"]][lo[0]:lo[0] + shp[0], lo[1]:lo[1] + shp[1], lo[2]:lo[2] + shp[2]])
                cut[lab] = (data, geo, lev)
                lvox = (vox * np.array(lev["factor"])).tolist()
                dst = out / "images" / lab / f"{bid}.tif"
                write_block_tif(dst, data, lvox)
                side = {"id": bid, "sample": sample, "level": lab, "dataset": lev["name"],
                        "factor": list(lev["factor"]), "voxel_um": lvox, "block_origin_l0": origin.tolist(),
                        "block_size_l0": size.tolist(), "margin_l0": margin.tolist(), **geo,
                        "dtype": str(data.dtype), "source": str(src)}
                cp.write_json(dst.with_suffix(".json"), side)
                entry[lab] = {k: side[k] for k in ("dataset", "padded_origin", "padded_shape", "inner_offset",
                                                   "inner_shape", "exact")}
            # the bare block at full resolution, for annotation
            if "L0" in cut:
                data, geo, _ = cut["L0"]
                off, shp = geo["inner_offset"], geo["inner_shape"]
                inner = data[off[0]:off[0] + shp[0], off[1]:off[1] + shp[1], off[2]:off[2] + shp[2]]
            else:
                o, s = origin, size
                inner = np.asarray(h5[full["name"]][o[0]:o[0] + s[0], o[1]:o[1] + s[1], o[2]:o[2] + s[2]])
            write_block_tif(out / "annotate" / f"{bid}.tif", inner, vox.tolist())
            # do the stored coarser levels line up with full resolution?
            if "L0" in cut:
                l0, g0, _ = cut["L0"]
                for lab, (data, geo, lev) in cut.items():
                    if lab == "L0":
                        continue
                    f = np.array(lev["factor"])
                    if np.any(np.array(g0["padded_origin"]) != np.array(geo["padded_origin"]) * f):
                        entry[lab]["alignment"] = {"status": "not checked: the cut starts at a different L0 position"}
                        continue
                    chk = alignment_check(l0, data, f)
                    entry[lab]["alignment"] = chk
                    if chk["status"] == "shifted":
                        log.warning("%s: stored %s fits L0 best when shifted by %s voxels (r %.3f vs %.3f at no "
                                    "shift)", bid, lab, chk["best_shift"], chk["r_best"], chk["r_at_zero_shift"])
                    else:
                        log.info("%s: %s lines up with L0 (r %.3f)", bid, lab, chk.get("r_at_zero_shift", float("nan")))
    report["voxel_um_l0"] = vox.tolist()
    report["env"] = cp.environment_info()
    shifted = [f"{b}/{lab}" for b, e in report["blocks"].items() for lab, v in e.items()
               if isinstance(v, dict) and v.get("alignment", {}).get("status") == "shifted"]
    report["summary"] = {"n_blocks": len(rows), "shifted": shifted}
    cp.write_json(out / "cut_report.json", report)
    log.info("wrote %d blocks to %s (images/<level>/<id>.tif + .json, annotate/<id>.tif) and cut_report.json%s",
             len(rows), out, f"; {len(shifted)} level(s) look SHIFTED, see cut_report.json" if shifted else "")


def cmd_cut_labels(a):
    """Cut the inner blocks out of a whole-volume label image at one level: <out>/<id>_masks.tif."""
    cp.require(a, "input", "blocks", "out")
    src, out = Path(a.input), Path(a.out)
    f = level_factor(a.level)
    rows = read_blocks(a.blocks)
    if a.sample:
        rows = [r for r in rows if not r.get("sample") or r["sample"] == a.sample]
    if a.ids:
        rows = [r for r in rows if r["id"] in set(a.ids)]
    if src.suffix.lower() in (".h5", ".hdf5"):
        h5 = open_h5(src)
        arr = h5[a.h5_dataset or "Data"]
    else:
        h5 = None
        arr = cp.open_array(src)
    try:
        if arr.ndim != 3:
            raise SystemExit(f"{src} is not a 3D label image (shape {arr.shape})")
        for r in rows:
            geo = block_geometry(r["origin"], r["size"], np.zeros(3, int), (f, f, f), np.array(arr.shape))
            o, s = geo["inner_origin"], geo["inner_shape"]
            lab = np.asarray(arr[o[0]:o[0] + s[0], o[1]:o[1] + s[1], o[2]:o[2] + s[2]])
            out.mkdir(parents=True, exist_ok=True)
            cp.save_labels_tif(out / f"{r['id']}_masks.tif", lab)
            log.info("%s: %s at %s, %d labels", r["id"], tuple(lab.shape), a.level, cp.n_objects(lab))
    finally:
        if h5 is not None:
            h5.close()


# --------------------------------------------------------------------------------------
# norm
# --------------------------------------------------------------------------------------
def plan_tissue_mask(img: np.ndarray):
    """CellposeAgent plan.py's tissue_mask(img, voxel_um, 0): Otsu on the log of the smoothed coarse image,
    closed, largest component, holes filled. Kept identical so norm.json matches what the cluster uses."""
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    from skimage.morphology import ball

    g = ndi.gaussian_filter(img.astype(np.float32), 1.5)
    lg = np.log(np.maximum(g, 1))
    thr = threshold_otsu(lg)
    m = lg > thr
    m = ndi.binary_closing(m, ball(2))
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    m = ndi.binary_fill_holes(m)
    return m, float(np.exp(thr))


def auto_norm(h5, level: int) -> dict:
    """plan.py --norm auto: the coarse level is the first (finest) level with at most 100 M voxels and a
    factor of at least the segmented level's; low is its 1st percentile, high the 99.25th percentile of its
    tissue (the 99.9th of everything if the mask is empty)."""
    levels = h5_levels(h5)
    coarse = [d for d in levels if np.prod(d["shape"]) <= MAX_COARSE_VOXELS and d["factor"][1] >= level]
    coarse = coarse[0] if coarse else levels[-1]
    img = np.asarray(h5[coarse["name"]][:])
    mask, thr = plan_tissue_mask(img)
    low = float(np.percentile(img, 1))
    high = float(np.percentile(img[mask], 99.25)) if mask.any() else float(np.percentile(img, 99.9))
    return {"low": low, "high": high, "coarse_level": coarse["name"], "coarse_shape": list(coarse["shape"]),
            "otsu_threshold": thr, "tissue_fraction": float(mask.mean()), "segmented_level": level,
            "rule": "plan.py --norm auto: 1st percentile of the coarse level; 99.25th percentile inside its tissue"}


def cmd_norm(a):
    cp.require(a, "out")
    out = Path(a.out)
    if a.set:
        low, high = (float(v) for v in a.set)
        entry = {"low": low, "high": high, "method": "set"}
        sample = a.sample or (sample_name(a.input) if a.input else None)
    elif a.from_job:
        job = json.loads(Path(a.from_job).read_text())
        norm = (job.get("cellpose") or {}).get("normalize")
        if not norm:
            raise SystemExit(f"{a.from_job} normalises each block itself (--norm block): it has no fixed low/high")
        low, high = (float(v) for v in norm)
        src = (job.get("input") or {}).get("path")
        entry = {"low": low, "high": high, "method": "job", "job": str(a.from_job), "source": src}
        sample = a.sample or (sample_name(src) if src else None)
    else:
        cp.require(a, "input")
        with open_h5(Path(a.input)) as h5:
            entry = {**auto_norm(h5, a.level), "method": "auto", "source": str(a.input)}
        low, high = entry["low"], entry["high"]
        sample = a.sample or sample_name(a.input)
    if not sample:
        raise SystemExit("pass --sample: the name to store these bounds under")
    if not high > low:
        raise SystemExit(f"high ({high:g}) must be above low ({low:g})")
    entry["created"] = datetime.datetime.now().isoformat(timespec="seconds")
    table = json.loads(out.read_text()) if out.exists() else {}
    if sample in table and not a.overwrite and (table[sample]["low"], table[sample]["high"]) != (low, high):
        raise SystemExit(f"{out} already has other bounds for {sample} ({table[sample]['low']:g}, "
                         f"{table[sample]['high']:g}); pass --overwrite to replace them")
    table[sample] = entry
    cp.write_json(out, table)
    log.info("%s: low %.1f, high %.1f (%s) -> %s", sample, low, high, entry["method"], out)
    if entry["method"] == "auto":
        log.info("coarse level %s %s, Otsu %.0f counts, %.1f%% tissue", entry["coarse_level"],
                 tuple(entry["coarse_shape"]), entry["otsu_threshold"], 100 * entry["tissue_fraction"])
    log.info("Cellpose-SAM: segment ... --norm-range %.1f %.1f;  muSAM2: run_musam2_blocks.py ... --norm-json %s "
             "--sample %s", low, high, out, sample)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-v", "--verbose", action="store_true")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("place", parents=[common], help="choose block positions; writes blocks.csv")
    p.add_argument("--tissue-mask", help="tissue mask TIFF from cellpose_pipeline.py make-mask")
    p.add_argument("--spot-mask", help="spot mask TIFF from make-mask --spots (one threshold)")
    p.add_argument("--input", help="the .lux.h5, for the volume's shape (else the tissue mask's _params.json)")
    p.add_argument("--out", help="blocks.csv to write; a _qc.png and _place_params.json go beside it")
    p.add_argument("--sample", help="sample name in blocks.csv. Default: the input's name")
    p.add_argument("--block", type=int, nargs=3, default=[64, 512, 512], metavar=("Z", "Y", "X"),
                   help="block size in L0 voxels. Default: 64 512 512")
    p.add_argument("--align", type=int, default=8,
                   help="origins are multiples of this, so blocks fall on whole voxels of coarser levels. Default: 8")
    p.add_argument("--stride", type=int, nargs=3, metavar=("Z", "Y", "X"),
                   help="spacing of the candidate positions. Default: half the block in Z, a quarter in Y and X")
    p.add_argument("--gap", type=int, nargs=3, default=[16, 64, 64], metavar=("Z", "Y", "X"),
                   help="minimum distance between blocks; the default, cut's margin, keeps padded blocks apart")
    p.add_argument("--min-tissue", type=float, default=0.9,
                   help="fraction of a block that must be tissue for it to count as inside tissue. Default: 0.9")
    p.add_argument("--n-dense", type=int, default=3)
    p.add_argument("--n-medium", type=int, default=3)
    p.add_argument("--n-sparse", type=int, default=3)
    p.add_argument("--n-empty", type=int, default=2, help="tissue blocks without spots (false positives)")
    p.add_argument("--n-tune", type=int, default=3,
                   help="tuning blocks, spread over the density strata; --add tune:... blocks count. Default: 3")
    p.add_argument("--add", action="append", metavar="ROLE:STRATUM:Z,Y,X[:SZ,SY,SX]",
                   help="a block placed by hand (repeat): e.g. test:hard:400,1024,256 for a hard region, or "
                        "tune:report:536,768,304:100,512,512 for the deconvolution report's slab")
    p.add_argument("--seed", type=int, default=0, help="seed of the random draw; recorded in blocks.csv")
    p.add_argument("--append", action="store_true", help="add blocks to an existing blocks.csv (e.g. a 2nd sample)")
    p.add_argument("--overwrite", action="store_true", help="replace an existing blocks.csv")
    p.set_defaults(func=cmd_place)

    p = sub.add_parser("cut", parents=[common], help="write padded blocks at each level + the annotation blocks")
    p.add_argument("--input", help="the .lux.h5 to cut from (raw, or later a deconvolved copy)")
    p.add_argument("--blocks", help="blocks.csv")
    p.add_argument("--out", help="evaluation folder: gets images/<level>/, annotate/ and cut_report.json")
    p.add_argument("--levels", nargs="+", default=["L0", "L2"], help="Default: L0 L2")
    p.add_argument("--margin", type=int, nargs=3, default=[16, 64, 64], metavar=("Z", "Y", "X"),
                   help="context on each side in L0 voxels, divided by the factor at coarser levels. Default: 16 64 64")
    p.add_argument("--sample", help="cut only this sample's blocks. Default: the input's name")
    p.add_argument("--ids", nargs="+", help="cut only these blocks")
    p.add_argument("--voxel-um", type=float, nargs=3, metavar=("Z", "Y", "X"),
                   help="L0 voxel size, if the file does not record it")
    p.set_defaults(func=cmd_cut)

    p = sub.add_parser("cut-labels", parents=[common], help="cut the blocks out of a whole-volume label image")
    p.add_argument("--input", help="labels: zarr array, TIFF, or HDF5 (with --h5-dataset)")
    p.add_argument("--h5-dataset", help="dataset inside an HDF5 input. Default: Data")
    p.add_argument("--blocks", help="blocks.csv")
    p.add_argument("--out", help="folder for <id>_masks.tif (the block without margin)")
    p.add_argument("--level", default="L0", help="the level the labels are at (L0, L2 ...). Default: L0")
    p.add_argument("--sample", help="only this sample's blocks")
    p.add_argument("--ids", nargs="+", help="only these blocks")
    p.set_defaults(func=cmd_cut_labels)

    p = sub.add_parser("norm", parents=[common], help="the sample's fixed low/high, as plan.py --norm auto")
    p.add_argument("--input", help="the .lux.h5")
    p.add_argument("--out", help="norm.json (one entry per sample; other samples are kept)")
    p.add_argument("--sample", help="name to store the bounds under. Default: the input's name")
    p.add_argument("--level", type=int, default=2,
                   help="the level the cluster segments (plan.py --level), which bounds the coarse level. Default: 2")
    p.add_argument("--from-job", help="take low/high from a CellposeAgent job.json instead")
    p.add_argument("--set", type=float, nargs=2, metavar=("LOW", "HIGH"), help="store these values instead")
    p.add_argument("--overwrite", action="store_true", help="replace the sample's existing bounds")
    p.set_defaults(func=cmd_norm)
    return parser


def main(argv=None):
    a = build_parser().parse_args(argv)
    cp.setup_logging(a.verbose)
    a.func(a)


if __name__ == "__main__":
    main()
