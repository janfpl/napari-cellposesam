"""scripts/score_blocks.py: Cellpose's matching rule in 3D, ignored and small objects, splits and merges,
contrast, levels and margins, the census check and the paired bootstrap."""
import csv
import json

import numpy as np
import pytest

from ._eval_synthetic import VOXEL_UM, block_case, write_points

import eval_blocks as eb  # noqa: E402  (scripts/ is on sys.path via _eval_synthetic)
import score_blocks as sb  # noqa: E402

MARGIN = np.array([8, 16, 16])


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def setup_eval(tmp_path, n_blocks=1, census=None, points_scale=None):
    """An evaluation folder as eval_blocks.py and the annotation leave it, holding the synthetic block case."""
    import tifffile

    c = block_case()
    shape = np.array(c["gt"].shape)
    root = tmp_path / "edu_eval"
    gt_dir = root / "gt_v1"
    gt_dir.mkdir(parents=True)
    (root / "annotate").mkdir()
    census = c["census"] if census is None else census
    scale = np.ones(3) if points_scale is None else np.asarray(points_scale)
    rows = []
    for k in range(1, n_blocks + 1):
        bid = f"B{k:02d}"
        origin = np.array([8 * k, 32, 32])
        rows.append({"id": bid, "role": "test", "stratum": "dense" if k % 2 else "sparse", "density": "",
                     "z0": origin[0], "y0": origin[1], "x0": origin[2], "size_z": shape[0], "size_y": shape[1],
                     "size_x": shape[2], "sample": "S1"})
        tifffile.imwrite(gt_dir / f"{bid}_masks.tif", c["gt"])
        write_points(gt_dir / f"{bid}_census.csv", np.array(census, float) * scale)
        write_points(gt_dir / f"{bid}_uncertain.csv", np.array(c["uncertain"], float) * scale)
        tifffile.imwrite(root / "annotate" / f"{bid}.tif", c["raw"])
        for level, f in (("L0", 1), ("L2", 2)):  # sidecars as eval_blocks.py cut writes them
            geo = eb.block_geometry(origin, shape, MARGIN, (f, f, f), np.array([512, 512, 512]) // f)
            side = {"id": bid, "level": level, "factor": [f] * 3, "voxel_um": [v * f for v in VOXEL_UM],
                    "block_origin_l0": origin.tolist(), "block_size_l0": shape.tolist(), **geo}
            (root / "images" / level).mkdir(parents=True, exist_ok=True)
            (root / "images" / level / f"{bid}.json").write_text(json.dumps(side))
    eb.write_blocks(root / "blocks.csv", rows)
    return root, c


def sidecar(root, level, bid="B01"):
    return json.loads((root / "images" / level / f"{bid}.json").read_text())


def padded(lab, side):
    """lab placed in the padded block, with an object in the margin that the scorer must crop away."""
    out = np.zeros(side["padded_shape"], lab.dtype)
    o, s = side["inner_offset"], side["inner_shape"]
    out[o[0]:o[0] + s[0], o[1]:o[1] + s[1], o[2]:o[2] + s[2]] = lab
    out[0:3, 0:6, 0:6] = 999
    return out


def write_pred(folder, name, lab, n_blocks=1):
    import tifffile

    folder.mkdir(parents=True, exist_ok=True)
    for k in range(1, n_blocks + 1):
        tifffile.imwrite(folder / name.format(bid=f"B{k:02d}"), lab)
    return folder


def score(root, preds, *extra):
    sb.main(["--gt", str(root / "gt_v1"), "--blocks", str(root / "blocks.csv"), "--images", str(root / "images"),
             "--pred", *map(str, preds), "--out", str(root / "scores"), "--background-offset", "113",
             "--bootstrap", "200", *extra])
    return root / "scores"


def test_known_errors(tmp_path):
    root, c = setup_eval(tmp_path)
    out = score(root, [write_pred(root / "preds" / "X" / "L0", "{bid}_masks.tif", c["pred"])])
    row = read_csv(out / "per_block.csv")[0]
    assert (row["config"], row["level"], row["prediction"]) == ("X/L0", "L0", "inner")
    expect = {"n_gt": 6, "n_pred": 6, "n_gt_ignored": 1, "n_gt_small": 1, "n_pred_in_ignored": 1, "n_pred_small": 1,
              "tp_50": 4, "fp_50": 2, "fn_50": 2, "tp_75": 1, "fp_75": 5, "fn_75": 5, "tp_90": 1,
              "n_split": 1, "n_merge": 1, "centroid_tp": 3, "centroid_fp": 3, "centroid_fn": 3}
    assert {k: int(float(row[k])) for k in expect} == expect
    assert float(row["f1_50"]) == pytest.approx(8 / 12, abs=1e-4)
    assert float(row["ap_50"]) == pytest.approx(4 / 8, abs=1e-4)
    assert float(row["count_error"]) == pytest.approx(0, abs=1e-4)
    assert read_csv(out / "census_check.csv") == []
    contrast = {r["contrast_bin"]: r for r in read_csv(out / "contrast.csv")}
    assert contrast["<1.5"]["n_gt"] == "1" and float(contrast["<1.5"]["recall"]) == 0  # the dim nucleus C
    assert contrast[">=2.5"]["n_gt"] == "5" and float(contrast[">=2.5"]["recall"]) == pytest.approx(0.8)
    gt_rows = {int(r["label"]): r for r in read_csv(out / "per_object_gt.csv")}
    assert float(gt_rows[3]["contrast"]) == pytest.approx((600 - 113) / (460 - 113), rel=1e-3)
    assert gt_rows[4]["split"] == "1" and gt_rows[1]["volume_ratio"] == "1.0"
    errors = read_csv(out / "errors" / "X_L0" / "B01_errors.csv")
    assert sorted(r["error"] for r in errors) == sorted(
        ["missed", "missed", "split", "false positive", "false positive", "merge"])
    assert {"axis-0", "axis-1", "axis-2"} <= set(errors[0])  # napari reads these as point coordinates


def test_matching_is_maximum_matching_like_cellpose():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    rng = np.random.default_rng(0)
    for _ in range(300):
        n, m = rng.integers(1, 8, 2)
        iou = rng.random((n, m)) * (rng.random((n, m)) < 0.5)
        for th in (0.3, 0.5, 0.75):
            gi, pi = sb.match(iou, th)
            assert np.all(iou[gi, pi] >= th)
            assert len(set(gi)) == len(gi) and len(set(pi)) == len(pi)
            best = int((maximum_bipartite_matching(csr_matrix(iou >= th), perm_type="column") >= 0).sum())
            assert len(gi) == best


def test_same_counts_as_cellpose_metrics():
    metrics = pytest.importorskip("cellpose.metrics")
    c = block_case()
    gt, n_gt = sb.relabel(c["gt"])
    pred, n_pred = sb.relabel(c["pred"])
    n_gt, n_pred = len(n_gt), len(n_pred)
    iou = sb.iou_from_overlap(sb.overlap_matrix(gt, pred, n_gt, n_pred))
    th = [0.5, 0.75, 0.9]
    _, tp, fp, fn = metrics.average_precision([gt], [pred], threshold=th)
    assert [len(sb.match(iou, t)[0]) for t in th] == [int(v) for v in np.ravel(tp)]
    assert [n_pred - len(sb.match(iou, t)[0]) for t in th] == [int(v) for v in np.ravel(fp)]


def test_relabel():
    lab = np.array([[[0, 7, 7], [2 ** 30, 0, 3]]], np.uint32)
    rel, ids = sb.relabel(lab)
    assert rel.tolist() == [[[0, 2, 2], [3, 0, 1]]] and ids.tolist() == [3, 7, 2 ** 30]
    rel, ids = sb.relabel(np.array([[[True, False]]]))
    assert rel.tolist() == [[[1, 0]]]


def test_margins_and_levels(tmp_path):
    root, c = setup_eval(tmp_path)
    gt = c["gt"]
    d0 = write_pred(root / "preds" / "P" / "L0", "{bid}_masks.tif", padded(gt, sidecar(root, "L0")))
    d2 = write_pred(root / "preds" / "P" / "L2", "{bid}.tif", padded(gt[::2, ::2, ::2], sidecar(root, "L2")))
    out = score(root, [d0, d2])
    rows = {r["config"]: r for r in read_csv(out / "per_block.csv")}
    p0, p2 = rows["P/L0"], rows["P/L2"]
    assert (p0["level"], p0["prediction"]) == ("L0", "padded")
    assert float(p0["f1_50"]) == 1.0 and float(p0["f1_90"]) == 1.0 and p0["n_pred"] == "6"
    assert (p2["level"], p2["prediction"]) == ("L2", "padded")
    assert p2["tp_50"] == "6" and p2["n_pred"] == "6"  # nearest-neighbour 2x keeps every nucleus at IoU 0.5


def test_census_check(tmp_path):
    c = block_case()
    census = [p for p, k in zip(c["census"], "ABCDEF_") if k != "D"] + [(30, 90, 90)]
    root, _ = setup_eval(tmp_path, census=census)
    out = score(root, [write_pred(root / "preds" / "X" / "L0", "{bid}_masks.tif", c["pred"])])
    issues = sorted((r["issue"], r["label"]) for r in read_csv(out / "census_check.csv"))
    assert issues == [("census point outside every mask", ""), ("mask without a point", "4")]


def test_points_saved_in_um_are_detected(tmp_path):
    root, c = setup_eval(tmp_path, points_scale=VOXEL_UM)
    out = score(root, [write_pred(root / "preds" / "X" / "L0", "{bid}_masks.tif", c["pred"])])
    assert read_csv(out / "census_check.csv") == []
    assert read_csv(out / "per_block.csv")[0]["n_gt_ignored"] == "1"


def test_bootstrap_paired_and_run_log(tmp_path):
    root, c = setup_eval(tmp_path, n_blocks=4)
    good = write_pred(root / "preds" / "P" / "L0", "{bid}_masks.tif", c["gt"], n_blocks=4)
    bad = write_pred(root / "preds" / "X" / "L0", "{bid}_masks.tif", c["pred"], n_blocks=4)
    with open(bad / "segment_log.csv", "w", newline="") as f:
        f.write("file,shape,n_objects,seconds,status,gpu_peak_mb\n")
        for k in range(1, 5):
            f.write(f"B{k:02d}.tif,48x128x128,8,10.0,ok,1234.5\n")
        f.write("B01.tif,48x128x128,0,1.0,error: out of memory,\n")  # a failed retry is ignored
    out = score(root, [good, bad, f"self={root / 'gt_v1'}"])
    summary = {(r["config"], r["metric"]): r for r in read_csv(out / "summary.csv")}
    assert float(summary[("P/L0", "f1_50")]["value"]) == 1.0
    assert float(summary[("self", "f1_90")]["value"]) == 1.0  # ground truth against itself
    x = summary[("X/L0", "f1_50")]
    assert float(x["value"]) == pytest.approx(8 / 12, abs=1e-4) and x["n_blocks"] == "4"
    assert float(x["ci_low"]) == pytest.approx(8 / 12, abs=1e-4)  # identical blocks: no spread
    assert float(summary[("X/L0", "gpu_peak_mb")]["value"]) == 1234.5
    assert float(summary[("X/L0", "gpu_s_per_mvox")]["value"]) == pytest.approx(10 / (48 * 128 * 128 / 1e6), rel=1e-3)
    paired = {(r["config"], r["metric"]): r for r in read_csv(out / "paired.csv")}
    d = paired[("X/L0", "f1_50")]
    assert d["reference"] == "P/L0" and float(d["difference"]) == pytest.approx(8 / 12 - 1, abs=1e-4)
    assert float(d["ci_high"]) < 0
    strata = {(r["config"], r["stratum"]) for r in read_csv(out / "strata.csv")}
    assert ("X/L0", "dense") in strata and ("X/L0", "sparse") in strata
