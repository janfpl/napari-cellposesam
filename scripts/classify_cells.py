#!/usr/bin/env python3
"""
classify_cells.py - sort segmented cells into groups with a random-forest classifier.

You mark a few example cells of each type in napari (one Points layer per type),
the script measures every cell (size, shape, intensity/colour), learns the types
from your examples, and assigns a type to every cell in every image.

  train   learn from examples on one image, classify that image, save the classifier
  apply   classify every image in a folder with a saved classifier

Examples:
  python classify_cells.py train --image raw/sample.tif --masks seg/sample_masks.tif \
      --examples examples/ --out classes/ --pixel-size 0.65
  python classify_cells.py apply --model classes/cell_classifier.joblib \
      --images raw/ --masks seg/ --out classes/ --pixel-size 0.65

The examples folder holds one CSV per cell type, saved from napari Points layers
(File > Save Selected Layers...). The file name is the type name: conidia.csv, hyphae.csv.

Requires: numpy, pandas, scikit-image, scikit-learn, tifffile, joblib
(pip install scikit-learn pandas scikit-image tifffile joblib).
"""
import argparse
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("classify_cells")
IMG_EXT = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


def read_image(path):
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        return tifffile.imread(path)
    from skimage.io import imread

    return imread(path)


def intensity_channels_last(img, labels_shape):
    """Return the intensity image with channels last, matching the label image's shape."""
    img = np.asarray(img)
    if img.shape == tuple(labels_shape):
        return img
    if img.ndim == len(labels_shape) + 1:
        if img.shape[:-1] == tuple(labels_shape):  # Y X C (e.g. RGB)
            return img
        if img.shape[1:] == tuple(labels_shape):  # C Y X
            return np.moveaxis(img, 0, -1)
    raise SystemExit(f"image shape {img.shape} does not match masks shape {tuple(labels_shape)}")


def measure(labels, image, pixel_size=1.0):
    """One row per cell: size, shape and intensity features."""
    from skimage.measure import regionprops_table

    labels = np.asarray(labels).astype(np.int32)
    image = intensity_channels_last(image, labels.shape)
    is3d = labels.ndim == 3
    props = ["label", "area", "axis_major_length", "axis_minor_length", "solidity", "extent",
             "intensity_mean", "intensity_min", "intensity_max", "centroid"]
    if not is3d:
        props += ["perimeter", "eccentricity"]
    try:  # scikit-image >= 0.23 measures intensity_std itself
        t = pd.DataFrame(regionprops_table(labels, intensity_image=image, properties=props + ["intensity_std"]))
    except (AttributeError, KeyError, ValueError):
        t = pd.DataFrame(regionprops_table(labels, intensity_image=image, properties=props,
                                           extra_properties=(intensity_std,)))
    unit = pixel_size ** (3 if is3d else 2)
    t["size_um"] = t["area"] * unit  # µm² (2D) or µm³ (3D) when --pixel-size is given
    t["aspect_ratio"] = t["axis_major_length"] / t["axis_minor_length"].replace(0, np.nan)
    if not is3d:
        t["circularity"] = (4 * math.pi * t["area"] / t["perimeter"].replace(0, np.nan) ** 2).clip(upper=1)
    return t.fillna(0)


def intensity_std(region_mask, intensity):
    """Fallback for scikit-image < 0.23."""
    return np.std(intensity[region_mask], axis=0)


def feature_columns(table):
    skip = {"label"} | {c for c in table.columns if c.startswith("centroid")}
    return [c for c in table.columns if c not in skip]


def read_examples(folder, labels, points_scale=1.0):
    """{label: class} from napari Points CSVs, one file per class."""
    rows = []
    for f in sorted(Path(folder).glob("*.csv")):
        pts = pd.read_csv(f)
        axes = sorted(c for c in pts.columns if c.startswith("axis-"))
        if len(axes) != labels.ndim:
            raise SystemExit(f"{f.name}: {len(axes)}D points but {labels.ndim}D masks")
        coords = np.rint(pts[axes].to_numpy() / points_scale).astype(int)
        inside = np.all((coords >= 0) & (coords < np.array(labels.shape)), axis=1)
        ids = np.zeros(len(coords), int)
        ids[inside] = labels[tuple(coords[inside].T)]
        n_bg = int((ids == 0).sum())
        if n_bg:
            log.warning("%s: %d of %d points are not on a cell and are ignored", f.name, n_bg, len(ids))
        if len(ids) and n_bg > 0.5 * len(ids):
            log.warning("most points miss the cells: if the image has a physical scale in napari, "
                        "pass --points-scale <pixel size>")
        rows += [{"label": int(i), "class": f.stem} for i in ids if i > 0]
    if not rows:
        raise SystemExit(f"no usable example points in {folder}")
    ex = pd.DataFrame(rows).drop_duplicates()
    clash = ex[ex.duplicated("label", keep=False)]
    if len(clash):
        log.warning("cells marked as more than one class are ignored: %s", sorted(clash["label"].unique()))
        ex = ex[~ex["label"].isin(clash["label"])]
    return ex


def classify(bundle, table):
    X = table[bundle["features"]].to_numpy()
    proba = bundle["model"].predict_proba(X)
    out = table.copy()
    out.insert(1, "class", bundle["model"].classes_[proba.argmax(1)])
    out.insert(2, "probability", proba.max(1).round(3))
    for k, c in enumerate(bundle["model"].classes_):
        out[f"p_{c}"] = proba[:, k].round(3)
    return out


def write_outputs(stem, labels, result, classes, out, summary_rows):
    import tifffile

    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / f"{stem}_classes.csv", index=False)
    # class map: 0 = background, 1..K = class in the order of `classes`, for viewing as a napari Labels layer
    lut = np.zeros(int(labels.max()) + 1, np.uint8)
    code = {c: i + 1 for i, c in enumerate(classes)}
    lut[result["label"].to_numpy()] = result["class"].map(code).to_numpy()
    tifffile.imwrite(out / f"{stem}_class_map.tif", lut[labels], compression="zlib")
    n = len(result)
    for c in classes:
        sel = result[result["class"] == c]
        summary_rows.append({"file": stem, "class": c, "class_map_value": code[c], "count": len(sel),
                             "fraction": round(len(sel) / n, 4) if n else 0,
                             "median_size_um": round(float(sel["size_um"].median()), 3) if len(sel) else ""})
    log.info("%s: %s", stem, ", ".join(f"{c} {int((result['class'] == c).sum())}" for c in classes))


def cmd_train(a):
    from joblib import dump
    from sklearn.ensemble import RandomForestClassifier

    labels = np.asarray(read_image(a.masks)).astype(np.int32)
    table = measure(labels, read_image(a.image), a.pixel_size)
    ex = read_examples(a.examples, labels, a.points_scale)
    train = ex.merge(table, on="label")
    counts = train["class"].value_counts()
    log.info("examples per class: %s", ", ".join(f"{c} {n}" for c, n in counts.items()))
    if counts.size < 2:
        raise SystemExit("need examples of at least two classes")
    if counts.min() < 10:
        log.warning("fewer than 10 examples for some classes; 20-50 per class gives a more reliable classifier")
    feats = feature_columns(table)
    model = RandomForestClassifier(n_estimators=500, class_weight="balanced", oob_score=True,
                                   random_state=0, n_jobs=-1)
    model.fit(train[feats].to_numpy(), train["class"].to_numpy())
    log.info("out-of-bag accuracy on your examples: %.2f (estimate of accuracy on unseen cells)", model.oob_score_)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "features": feats, "ndim": labels.ndim, "pixel_size": a.pixel_size}
    dump(bundle, out / "cell_classifier.joblib")
    train.to_csv(out / "training_examples.csv", index=False)
    pd.DataFrame({"feature": feats, "importance": model.feature_importances_.round(4)}) \
        .sort_values("importance", ascending=False).to_csv(out / "feature_importance.csv", index=False)
    summary = []
    write_outputs(Path(a.masks).stem.removesuffix("_masks"), labels, classify(bundle, table),
                  list(model.classes_), out, summary)
    pd.DataFrame(summary).to_csv(out / "class_summary.csv", index=False)
    log.info("saved %s", out / "cell_classifier.joblib")


def cmd_apply(a):
    from joblib import load

    bundle = load(a.model)
    if a.pixel_size != bundle["pixel_size"]:
        log.warning("--pixel-size %s differs from training (%s); size features will not match",
                    a.pixel_size, bundle["pixel_size"])
    out, summary = Path(a.out), []
    mask_files = sorted(p for p in Path(a.masks).iterdir() if p.stem.endswith("_masks") and p.suffix.lower() in IMG_EXT)
    if not mask_files:
        raise SystemExit(f"no *_masks.tif files in {a.masks}")
    for mf in mask_files:
        stem = mf.stem.removesuffix("_masks")
        img_path = next((Path(a.images) / f"{stem}{e}" for e in IMG_EXT if (Path(a.images) / f"{stem}{e}").exists()), None)
        if img_path is None:
            log.warning("no image named %s.* in %s; skipped", stem, a.images)
            continue
        labels = np.asarray(read_image(mf)).astype(np.int32)
        if labels.ndim != bundle["ndim"]:
            log.warning("%s is %dD but the classifier was trained on %dD; skipped", mf.name, labels.ndim, bundle["ndim"])
            continue
        table = measure(labels, read_image(img_path), a.pixel_size)
        write_outputs(stem, labels, classify(bundle, table), list(bundle["model"].classes_), out, summary)
    pd.DataFrame(summary).to_csv(out / "class_summary.csv", index=False)
    log.info("wrote %s", out / "class_summary.csv")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="learn cell types from example points")
    t.add_argument("--image", required=True, help="intensity image the examples were marked on")
    t.add_argument("--masks", required=True, help="its label image (<name>_masks.tif)")
    t.add_argument("--examples", required=True, help="folder of napari Points CSVs, one per class")
    t.add_argument("--points-scale", type=float, default=1.0,
                   help="divide point coordinates by this (use the pixel size if napari showed the image in µm)")
    a_ = sub.add_parser("apply", help="classify a folder of images with a saved classifier")
    a_.add_argument("--model", required=True, help="cell_classifier.joblib from train")
    a_.add_argument("--images", required=True, help="folder of intensity images <name>.tif")
    a_.add_argument("--masks", required=True, help="folder of label images <name>_masks.tif")
    for q in (t, a_):
        q.add_argument("--out", required=True, help="output folder")
        q.add_argument("--pixel-size", type=float, default=1.0,
                       help="µm per pixel, for sizes in µm; use the same value for train and apply")
        q.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    {"train": cmd_train, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
