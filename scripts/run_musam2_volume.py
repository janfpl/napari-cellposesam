#!/usr/bin/env python3
"""
run_musam2_volume.py - muSAM2 (micro_sam 2) or Cellpose-SAM 3D segmentation of a whole .lux.h5 level,
block by block (--engine ais/apg for muSAM2, --engine cellpose for Cellpose-SAM; both use the same blocks,
tissue skipping, fixed normalization and stitching, so their results compare directly).

Run muSAM2 in its own environment (micro_sam 2.x; on Windows put the env's Library\\bin on PATH so torch
finds cuDNN); run Cellpose-SAM in the cellpose-sam environment. Examples (EdU stack, full resolution):
  python scripts/run_musam2_volume.py --input Cam_right_00000.lux.h5 --out preds/MS1_fullstack/L0 \\
      --norm-json edu_eval/norm.json --model hvit_l_cells --engine ais
  python scripts/run_musam2_volume.py --input Cam_right_00000.lux.h5 --out preds/CP1_fullstack/L0 \\
      --norm-json edu_eval/norm.json --model cpsam_v2 --engine cellpose --batch-size 16
On an 8 GB card, Cellpose-SAM's default batch (64) overflows GPU memory and runs ~4x slower; use 16.

The volume is cut into core blocks (default 64 x 512 x 512 at the chosen level), each read with a halo of
context (default 16 x 64 x 64). Blocks whose core holds no tissue (Otsu on a coarse level, as
eval_blocks.py norm computes it) are skipped. Each padded block is segmented with run_musam2_blocks.py's
engine and fixed normalization. Stitching: an object is kept by the block whose core holds its centroid,
and written only onto voxels no earlier object took. With a halo larger than half a nucleus, every
object is seen whole by the block that keeps it, and no object is kept twice.

Output in --out:
  labels.zarr        uint32 labels, same shape as the level (chunks 64 x 512 x 512)
  blocks.csv         one row per block: origin, tissue, status, objects kept, seconds, GPU peak
  objects.csv        one row per object: label, centroid z/y/x (voxels of the level), volume in voxels
  run_params.json
The run resumes: blocks already in blocks.csv with status ok are skipped.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_musam2_blocks as rb  # noqa: E402

log = logging.getLogger("run_musam2_volume")
BLOCK_FIELDS = ["bz", "by", "bx", "z0", "y0", "x0", "tissue_frac", "status", "n_seg", "n_kept", "seconds",
                "gpu_peak_mb", "label_offset"]


def tissue_mask(f, threshold, coarse_name):
    from scipy import ndimage

    coarse = f[coarse_name][...].astype(np.float32)
    m = ndimage.gaussian_filter(coarse, 1.0) > threshold
    return ndimage.binary_dilation(m, iterations=2)


def level_factor(full_shape, coarse_shape):
    return [full_shape[i] / coarse_shape[i] for i in range(3)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help=".lux.h5")
    p.add_argument("--dataset", default="Data", help="level to segment. Default: Data (full resolution)")
    p.add_argument("--out", required=True)
    p.add_argument("--norm-json", required=True)
    p.add_argument("--sample")
    p.add_argument("--model", default="hvit_l_cells")
    p.add_argument("--engine", default="ais", choices=["ais", "apg", "cellpose"],
                   help="ais/apg: muSAM2 (--model hvit_*); cellpose: Cellpose-SAM 3D (--model cpsam_v2)")
    p.add_argument("--anisotropy", type=float, default=3.08, help="cellpose only. Default: 3.08")
    p.add_argument("--cellprob-threshold", type=float, default=0.0, help="cellpose only. Default: 0")
    p.add_argument("--block", type=int, nargs=3, default=[64, 512, 512])
    p.add_argument("--halo", type=int, nargs=3, default=[16, 64, 64])
    p.add_argument("--coarse", default="Data_4_4_4", help="level for the tissue mask")
    p.add_argument("--min-tissue", type=float, default=0.0, help="skip blocks whose core tissue fraction is <= this")
    p.add_argument("--batch-size", default="auto")
    p.add_argument("--device")
    p.add_argument("--foreground-threshold", type=float)
    p.add_argument("--min-object-size", type=int)
    p.add_argument("--limit", type=int, help="stop after this many blocks (for timing)")
    p.add_argument("--only", type=int, nargs=3, action="append", metavar=("BZ", "BY", "BX"),
                   help="run only these block indices")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    import h5py
    import zarr

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    norm = json.loads(Path(a.norm_json).read_text())
    sample = a.sample or next(iter(norm))
    low, high = float(norm[sample]["low"]), float(norm[sample]["high"])
    otsu = float(norm[sample].get("otsu_threshold", 0))
    nb = rb.norm_bounds(low, high)

    f = h5py.File(a.input, "r")
    ds = f[a.dataset]
    shape = ds.shape
    tissue = tissue_mask(f, otsu, a.coarse)
    fac = level_factor(shape, tissue.shape)
    B, H = a.block, a.halo
    grid = [int(np.ceil(shape[i] / B[i])) for i in range(3)]
    log.info("%s %s %s, blocks %s -> grid %s; norm %g-%g; tissue %.1f%% (Otsu %g on %s)", a.input, a.dataset,
             shape, B, grid, low, high, 100 * tissue.mean(), otsu, a.coarse)

    zpath = out / "labels.zarr"
    if zpath.exists():
        labels = zarr.open(str(zpath), mode="r+")
    else:
        labels = zarr.open(str(zpath), mode="w", shape=shape, chunks=tuple(B), dtype="uint32", fill_value=0)

    # resume
    blog = out / "blocks.csv"
    done, next_label = set(), 1
    if blog.exists():
        with open(blog) as fh:
            for r in csv.DictReader(fh):
                if r["status"] in ("ok", "skipped"):
                    done.add((int(r["bz"]), int(r["by"]), int(r["bx"])))
                if r["status"] == "ok":
                    next_label = max(next_label, int(r["label_offset"]) + int(r["n_kept"]) + 1)
    new_blog = not blog.exists()
    olog = out / "objects.csv"
    new_olog = not olog.exists()

    eng_args = argparse.Namespace(model=a.model, checkpoint=None, device=a.device, engine=a.engine,
                                  tile_shape=None, halo=None, mode="sparse", quiet=True,
                                  batch_size=a.batch_size, devices=None, foreground_threshold=a.foreground_threshold,
                                  candidate_threshold=None, min_object_size=a.min_object_size, extra=None)
    t0 = time.time()
    if a.engine == "cellpose":
        from cellpose import models

        cp_model = models.CellposeModel(gpu=True, pretrained_model=a.model)
        cp_kw = dict(diameter=None, do_3D=True, z_axis=0, channel_axis=None, anisotropy=a.anisotropy,
                     cellprob_threshold=a.cellprob_threshold, normalize={"lowhigh": [low, high]},
                     batch_size=int(a.batch_size) if str(a.batch_size).isdigit() else 64)
        engine = None
        segment_block = lambda img, emb: cp_model.eval(img, **cp_kw)[0]  # noqa: E731
        weights = []
    else:
        engine = rb.load_engine(eng_args)
        segment_block = lambda img, emb: rb.segment(engine, img, eng_args, nb, emb)  # noqa: E731
        weights = rb.weight_files(eng_args)
    run_params = {"input": a.input, "dataset": a.dataset, "shape": list(shape), "block": B, "halo": H,
                  "grid": grid, "model": a.model, "engine": a.engine, "norm": {"low": low, "high": high},
                  "coarse": a.coarse, "otsu": otsu, "min_tissue": a.min_tissue,
                  "generate_kwargs": rb.generate_kwargs(eng_args), "model_load_seconds": round(time.time() - t0, 1),
                  "weights": weights, "env": rb.environment(eng_args),
                  "cellpose_kwargs": ({k: v for k, v in cp_kw.items()} if a.engine == "cellpose" else None),
                  "stitching": "object kept by the block whose core holds its centroid; first writer wins"}
    (out / "run_params.json").write_text(json.dumps(run_params, indent=2))

    blocks = [(i, j, k) for i in range(grid[0]) for j in range(grid[1]) for k in range(grid[2])]
    if a.only:
        blocks = [tuple(b) for b in a.only]
    n_run = 0
    emb_root = out / "_embeddings"
    with open(blog, "a", newline="") as bf, open(olog, "a", newline="") as of:
        bw = csv.DictWriter(bf, fieldnames=BLOCK_FIELDS)
        ow = csv.writer(of)
        if new_blog:
            bw.writeheader()
        if new_olog:
            ow.writerow(["label", "z", "y", "x", "voxels", "block"])
        for idx, (i, j, k) in enumerate(blocks, 1):
            if (i, j, k) in done:
                continue
            c0 = [i * B[0], j * B[1], k * B[2]]
            c1 = [min(c0[d] + B[d], shape[d]) for d in range(3)]
            t_sl = tuple(slice(int(c0[d] // fac[d]), max(int(np.ceil(c1[d] / fac[d])), int(c0[d] // fac[d]) + 1))
                         for d in range(3))
            tfrac = float(tissue[t_sl].mean())
            row = {"bz": i, "by": j, "bx": k, "z0": c0[0], "y0": c0[1], "x0": c0[2], "tissue_frac": round(tfrac, 4),
                   "n_seg": 0, "n_kept": 0, "seconds": 0, "gpu_peak_mb": "", "label_offset": next_label - 1}
            if tfrac <= a.min_tissue:
                row["status"] = "skipped"
                bw.writerow(row)
                bf.flush()
                continue
            if a.limit is not None and n_run >= a.limit:
                break
            n_run += 1
            p0 = [max(c0[d] - H[d], 0) for d in range(3)]
            p1 = [min(c1[d] + H[d], shape[d]) for d in range(3)]
            ts = time.time()
            rb.gpu_reset()
            emb = emb_root / f"b{i}_{j}_{k}.zarr"
            try:
                img = ds[p0[0]:p1[0], p0[1]:p1[1], p0[2]:p1[2]]
                seg = segment_block(img, emb)
                seg = np.asarray(seg)
                kept = stitch(seg, p0, c0, c1, labels, next_label, ow, (i, j, k))
                row["n_seg"] = int(len(np.unique(seg)) - (1 if (seg == 0).any() else 0))
                row["n_kept"] = kept
                next_label += kept
                row["status"] = "ok"
            except Exception as e:
                log.exception("block %s failed", (i, j, k))
                row["status"] = f"error: {e}"
            finally:
                import shutil

                shutil.rmtree(emb, ignore_errors=True)
            row["seconds"] = round(time.time() - ts, 1)
            peak, _ = rb.gpu_peaks()
            row["gpu_peak_mb"] = "" if peak is None else peak
            bw.writerow(row)
            bf.flush()
            of.flush()
            el = time.time() - t0
            log.info("[%d/%d] block %s tissue %.2f: %s, %d/%d objects kept, %.1fs (elapsed %.0f min)", idx,
                     len(blocks), (i, j, k), tfrac, row["status"], row["n_kept"], row["n_seg"], row["seconds"],
                     el / 60)
    log.info("done: %d labels in %s", next_label - 1, zpath)


def stitch(seg, p0, c0, c1, labels, start, ow, bid):
    """Keep objects whose centroid lies in the core; relabel from `start`; write where labels are still 0."""
    from scipy import ndimage

    ids = np.unique(seg)
    ids = ids[ids != 0]
    if ids.size == 0:
        return 0
    cents = np.array(ndimage.center_of_mass(np.ones_like(seg, dtype=np.uint8), seg, ids))
    sizes = ndimage.sum_labels(np.ones_like(seg, dtype=np.uint8), seg, ids)
    glob = cents + np.array(p0)
    keep = np.all((glob >= np.array(c0)) & (glob < np.array(c1)), axis=1)
    if not keep.any():
        return 0
    lut = np.zeros(int(seg.max()) + 1, dtype=np.uint32)
    new_ids = np.arange(start, start + int(keep.sum()), dtype=np.uint32)
    lut[ids[keep]] = new_ids
    relab = lut[seg]
    for nid, c, s in zip(new_ids, glob[keep], sizes[keep]):
        ow.writerow([int(nid), round(float(c[0]), 1), round(float(c[1]), 1), round(float(c[2]), 1), int(s),
                     "_".join(map(str, bid))])
    # bounding box of kept objects, to touch only what is needed
    nz = np.nonzero(relab)
    lo = [int(x.min()) for x in nz]
    hi = [int(x.max()) + 1 for x in nz]
    sub = relab[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    gsl = tuple(slice(p0[d] + lo[d], p0[d] + hi[d]) for d in range(3))
    cur = labels[gsl]
    write = (cur == 0) & (sub != 0)
    cur[write] = sub[write]
    labels[gsl] = cur
    return int(keep.sum())


if __name__ == "__main__":
    main()
