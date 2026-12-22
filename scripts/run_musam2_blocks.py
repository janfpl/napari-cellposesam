#!/usr/bin/env python3
"""
run_musam2_blocks.py - muSAM2 (micro_sam 2) automatic segmentation of a folder of 3D blocks, with one
fixed normalization for every block.

`micro_sam inference segmentation` normalizes each block by its own 2nd-98th percentiles. In a block
with few nuclei that stretches the background noise to the full range. This runner passes fixed bounds
instead (micro_sam's norm_bounds): the sample's low/high from `eval_blocks.py norm`, the same values the
cluster gives Cellpose-SAM. It also records what a comparison needs: seconds and peak GPU memory per
block, versions, and the SHA-256 of the weights.

Output in --out, named as cellpose_pipeline.py segment names it, so score_blocks.py reads both alike:
<block>_masks.tif, run_params.json and segment_log.csv (file, shape, n_objects, seconds, status,
gpu_peak_mb, gpu_reserved_mb).

Run it in the muSAM2 environment (micro_sam 2.x with torch). Example (EdU protocol, MS1 at L0):
  python scripts/run_musam2_blocks.py --input edu_eval/images/L0 --out edu_eval/preds/MS1/L0 \\
      --model hvit_l_cells --engine ais --norm-json edu_eval/norm.json --sample Cam_right_00000
`--norm block` gives micro_sam's own per-block normalization, as its command line does.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cellpose_pipeline as cp  # noqa: E402  (shared helpers; imports only stdlib and numpy)

log = logging.getLogger("run_musam2_blocks")

LOG_FIELDS = ["file", "shape", "n_objects", "seconds", "status", "gpu_peak_mb", "gpu_reserved_mb"]


# --------------------------------------------------------------------------------------
# normalization
# --------------------------------------------------------------------------------------
def resolve_bounds(a):
    """(low, high, where they came from), or None for each block's own percentiles (--norm block)."""
    if a.norm == "block":
        if a.norm_range or a.norm_json:
            raise SystemExit("--norm block uses each block's own percentiles; leave out --norm-range and --norm-json")
        return None
    if a.norm_range and a.norm_json:
        raise SystemExit("give either --norm-range or --norm-json, not both")
    if a.norm_range:
        low, high = (float(v) for v in a.norm_range)
        source = "--norm-range"
    elif a.norm_json:
        table = json.loads(Path(a.norm_json).read_text())
        sample = a.sample
        if sample is None:
            if len(table) != 1:
                raise SystemExit(f"{a.norm_json} holds {len(table)} samples ({', '.join(table)}); pass --sample")
            sample = next(iter(table))
        if sample not in table:
            raise SystemExit(f"{a.norm_json} has no sample {sample!r}; it has {', '.join(table)}")
        low, high = float(table[sample]["low"]), float(table[sample]["high"])
        source = f"{a.norm_json} [{sample}]"
    else:
        raise SystemExit("give the sample's fixed bounds (--norm-json or --norm-range), or --norm block for "
                         "micro_sam's per-block percentiles")
    if not high > low:
        raise SystemExit(f"high ({high:g}) must be above low ({low:g})")
    return low, high, source


def norm_bounds(low: float, high: float):
    """The form micro_sam's _volume_normalization_bounds gives for a single-channel volume: (lower, upper),
    each a float32 array of shape (1, 1, 1). normalize_raw maps lower to 0 and upper to 1, then clips."""
    return np.full((1, 1, 1), low, np.float32), np.full((1, 1, 1), high, np.float32)


def convert(value: str):
    """A pass-through value as int, float or text, as micro_sam's command line converts them."""
    for kind in (int, float):
        try:
            return kind(value)
        except ValueError:
            pass
    return value


def generate_kwargs(a) -> dict:
    kw = {}
    if a.foreground_threshold is not None:
        kw["foreground_threshold"] = a.foreground_threshold
    if a.candidate_threshold is not None:
        kw["candidate_threshold"] = a.candidate_threshold
    if a.min_object_size is not None:
        kw["min_object_size"] = a.min_object_size
    for item in a.extra or []:
        if "=" not in item:
            raise SystemExit(f"--extra takes KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        kw[k.strip().lstrip("-").replace("-", "_")] = convert(v.strip())
    return kw


def batch_size_arg(value):
    if value is None or str(value).lower() == "auto":
        return None
    try:
        return int(value)
    except ValueError:
        raise SystemExit(f"--batch-size takes a number or auto, got {value!r}") from None


# --------------------------------------------------------------------------------------
# muSAM2 (imported only here, so the rest runs and is tested without torch)
# --------------------------------------------------------------------------------------
def load_engine(a):
    """muSAM2's predictor and segmenter, built once for every block."""
    from micro_sam.v2.automatic_segmentation import get_predictor_and_segmenter

    return get_predictor_and_segmenter(model_type=a.model, checkpoint=a.checkpoint, device=a.device,
                                       segmentation_mode=a.engine, is_tiled=a.tile_shape is not None, ndim=3)


def segment(engine, img: np.ndarray, a, bounds, embedding_path):
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    predictor, segmenter = engine
    return automatic_instance_segmentation(
        predictor, segmenter, input_path=img, output_path=None, embedding_path=embedding_path, ndim=3,
        tile_shape=tuple(a.tile_shape) if a.tile_shape else None, halo=tuple(a.halo) if a.halo else None,
        mode=a.mode, device=a.device, verbose=not a.quiet, batch_size=batch_size_arg(a.batch_size),
        devices=a.devices, norm_bounds=bounds, **generate_kwargs(a))


def gpu_reset() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            for d in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(d)
    except Exception:
        pass


def gpu_peaks():
    """Peak memory PyTorch allocated and reserved on any GPU since gpu_reset(), in MB (None without CUDA).
    nvidia-smi shows more: the CUDA context adds a few hundred MB."""
    try:
        import torch

        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            alloc = max(torch.cuda.max_memory_allocated(d) for d in range(n)) / 2 ** 20
            reserved = max(torch.cuda.max_memory_reserved(d) for d in range(n)) / 2 ** 20
            return round(alloc, 1), round(reserved, 1)
    except Exception:
        pass
    return None, None


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def weight_files(a) -> list[dict]:
    """The weights used: --checkpoint, or the model and its decoder in micro_sam's model cache."""
    paths = []
    if a.checkpoint:
        paths.append(Path(a.checkpoint))
    else:
        try:
            from micro_sam.util import get_model_cache_directory

            cache = Path(get_model_cache_directory())
            paths += [cache / n for n in (a.model, f"{a.model}_decoder") if (cache / n).is_file()]
        except Exception as e:  # never fail a run over its bookkeeping
            log.warning("could not find the weights in micro_sam's cache: %s", e)
    registry = {}
    try:
        from micro_sam.v2.util import FINETUNED_HASHES as registry
    except Exception:
        pass
    out = []
    for p in paths:
        entry = {"name": p.name, "path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
        if p.name in registry:
            entry["registry_hash"] = registry[p.name]
        out.append(entry)
    return out


def environment(a) -> dict:
    info = {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
            "platform": platform.platform(), "micro_sam": cp.package_version("micro_sam"),
            "sam2": cp.package_version("sam2"), "torch": cp.package_version("torch"), "numpy": np.__version__,
            "MICROSAM_CACHEDIR": os.environ.get("MICROSAM_CACHEDIR", "")}
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = [torch.cuda.get_device_name(d) for d in range(torch.cuda.device_count())]
            info["cuda"] = torch.version.cuda
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info["gpu"] = "Apple MPS"
        else:
            info["gpu"] = "none (CPU)"
    except Exception:
        pass
    return info


# --------------------------------------------------------------------------------------
# main loop
# --------------------------------------------------------------------------------------
def list_blocks(folder: Path, pattern: str) -> list[Path]:
    files = [f for f in sorted(folder.glob(pattern)) if f.is_file() and f.suffix.lower() in (".tif", ".tiff")]
    return [f for f in files if not any(f.stem.endswith(s) for s in cp.NON_IMAGE_SUFFIXES)]


def run(a, load=load_engine, segment_fn=segment) -> None:
    import tifffile

    src, out = Path(a.input), Path(a.out)
    files = list_blocks(src, a.pattern) if src.is_dir() else [src]
    if not files:
        raise SystemExit(f"no TIFF blocks matching {a.pattern} in {src}")
    bounds = resolve_bounds(a)
    out.mkdir(parents=True, exist_ok=True)
    nb = norm_bounds(bounds[0], bounds[1]) if bounds else None
    log.info("%d blocks; %s %s; normalization %s", len(files), a.model, a.engine,
             f"fixed {bounds[0]:g}-{bounds[1]:g} ({bounds[2]})" if bounds else "per block (micro_sam default)")

    t_load = time.time()
    engine = load(a)
    load_seconds = round(time.time() - t_load, 1)
    run_params = {**cp.params(a), "normalization": ({"low": bounds[0], "high": bounds[1], "source": bounds[2]}
                                                    if bounds else "per block: micro_sam's 2nd-98th percentiles"),
                  "generate_kwargs": generate_kwargs(a), "model_load_seconds": load_seconds,
                  "weights": weight_files(a), "env": environment(a)}
    cp.write_json(out / "run_params.json", run_params)

    log_path = out / "segment_log.csv"
    new_log = not log_path.exists()
    with open(log_path, "a", newline="") as lf:
        lw = csv.DictWriter(lf, fieldnames=LOG_FIELDS)
        if new_log:
            lw.writeheader()
        for k, f in enumerate(files, 1):
            dst = out / f"{f.stem}_masks.tif"
            if dst.exists() and not a.overwrite:
                log.info("[%d/%d] %s exists, skipping", k, len(files), dst.name)
                continue
            # a fresh embedding store per block: micro_sam then encodes with these bounds (tiled APG
            # otherwise encodes each tile itself, with the block's own percentiles)
            emb = (out / "_embeddings" / f"{f.stem}.zarr") if nb is not None else None
            if emb is not None and emb.exists():
                shutil.rmtree(emb)
            gpu_reset()
            t0 = time.time()
            img, n_obj = None, 0
            try:
                img = np.asarray(tifffile.imread(f))
                if img.ndim != 3:
                    raise ValueError(f"expected a ZYX block, got shape {img.shape}")
                seg = segment_fn(engine, img, a, nb, emb)
                cp.save_labels_tif(dst, seg)
                n_obj = cp.n_objects(seg)
                status = "ok"
            except Exception as e:  # keep going, record it
                log.exception("%s failed", f.name)
                status = f"error: {e}"
            finally:
                if emb is not None and not a.keep_embeddings:
                    shutil.rmtree(emb, ignore_errors=True)
            dt = time.time() - t0
            peak, reserved = gpu_peaks()
            shape = "x".join(map(str, img.shape)) if img is not None else ""
            lw.writerow({"file": f.name, "shape": shape, "n_objects": n_obj, "seconds": round(dt, 1),
                         "status": status, "gpu_peak_mb": "" if peak is None else peak,
                         "gpu_reserved_mb": "" if reserved is None else reserved})
            lf.flush()
            log.info("[%d/%d] %s: %s, %d objects in %.1fs%s", k, len(files), f.name, status, n_obj, dt,
                     f", peak {peak:.0f} MB" if peak is not None else "")
    if nb is not None and not a.keep_embeddings:
        shutil.rmtree(out / "_embeddings", ignore_errors=True)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="folder of block TIFFs (e.g. edu_eval/images/L0) or one TIFF")
    p.add_argument("--out", required=True, help="output folder for <block>_masks.tif and the logs")
    p.add_argument("--pattern", default="*.tif", help="which files in --input. Default: *.tif")
    p.add_argument("--model", default="hvit_t_cells",
                   help="hvit_t_cells, hvit_s_cells, hvit_b_cells, hvit_l_cells, or the base of --checkpoint. "
                        "Default: hvit_t_cells (micro_sam's default)")
    p.add_argument("--checkpoint", help="a fine-tuned checkpoint (micro_sam train)")
    p.add_argument("--engine", default="ais", choices=["ais", "apg", "amg"], help="Default: ais")
    p.add_argument("--mode", default="sparse", choices=["sparse", "dense"],
                   help="AIS post-processing: sparse (flows, light microscopy) or dense (multicut). Default: sparse")
    g = p.add_argument_group("normalization (one of)")
    g.add_argument("--norm-json", help="norm.json from eval_blocks.py norm")
    g.add_argument("--sample", help="the sample in --norm-json (needed if it holds several)")
    g.add_argument("--norm-range", type=float, nargs=2, metavar=("LOW", "HIGH"), help="fixed intensities for 0 and 1")
    g.add_argument("--norm", default="fixed", choices=["fixed", "block"],
                   help="block: micro_sam's own per-block percentiles (round 2 of the protocol). Default: fixed")
    p.add_argument("--foreground-threshold", type=float, help="AIS and APG; default: micro_sam's")
    p.add_argument("--candidate-threshold", type=float, help="APG only; default: micro_sam's")
    p.add_argument("--min-object-size", type=int, help="voxels; default: micro_sam's (0)")
    p.add_argument("--extra", nargs="+", metavar="KEY=VALUE", help="other options for the segmenter's generate()")
    p.add_argument("--tile-shape", type=int, nargs=3, metavar=("Z", "Y", "X"),
                   help="tiles for large blocks; default: micro_sam's (untiled up to 768 px in-plane)")
    p.add_argument("--halo", type=int, nargs=3, metavar=("Z", "Y", "X"), help="tile overlap; default: micro_sam's")
    p.add_argument("--batch-size", default="auto", help="slices or tiles per model call, or auto. Default: auto")
    p.add_argument("--device", help="e.g. cuda, cuda:0, cpu. Default: the best available")
    p.add_argument("--devices", nargs="+", help="several GPUs; default: micro_sam's choice. Use one GPU for timing")
    p.add_argument("--keep-embeddings", action="store_true", help="keep each block's embeddings in <out>/_embeddings")
    p.add_argument("--overwrite", action="store_true", help="redo blocks that already have masks")
    p.add_argument("--quiet", action="store_true", help="no micro_sam progress output")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    cp.setup_logging(a.verbose)
    run(a)


if __name__ == "__main__":
    main()
