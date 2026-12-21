"""scripts/run_musam2_blocks.py with a stand-in for muSAM2 (no torch needed), plus the bounds format
checked against micro_sam's own normalization where micro_sam is installed."""
import csv
import json

import numpy as np
import pytest

from ._eval_synthetic import block_case

import run_musam2_blocks as rmb  # noqa: E402  (scripts/ is on sys.path via _eval_synthetic)


def args(*argv):
    return rmb.build_parser().parse_args(list(argv))


def blocks(tmp_path, n=2):
    import tifffile

    folder = tmp_path / "images" / "L0"
    folder.mkdir(parents=True)
    raw = block_case()["raw"]
    for k in range(1, n + 1):
        tifffile.imwrite(folder / f"B{k:02d}.tif", raw)
    return folder


def fake_engine():
    calls = []

    def load(a):
        return ("predictor", "segmenter")

    def segment(engine, img, a, bounds, embedding_path):
        from scipy import ndimage as ndi

        calls.append({"bounds": bounds, "embedding_path": embedding_path})
        if embedding_path is not None:
            embedding_path.mkdir(parents=True)  # as micro_sam writes its store there
        lo, hi = (float(b.ravel()[0]) for b in bounds) if bounds is not None else np.percentile(img, (2, 98))
        norm = np.clip((img.astype(np.float32) - lo) / (hi - lo + 1e-7), 0, 1)
        return ndi.label(norm > 0.5)[0]

    return load, segment, calls


def test_fixed_bounds_logs_and_cleanup(tmp_path):
    src = blocks(tmp_path)
    norm = tmp_path / "norm.json"
    norm.write_text(json.dumps({"S1": {"low": 113.0, "high": 2100.0}}))
    out = tmp_path / "preds" / "MS1" / "L0"
    load, segment, calls = fake_engine()
    a = args("--input", str(src), "--out", str(out), "--model", "hvit_l_cells", "--norm-json", str(norm),
             "--foreground-threshold", "0.4", "--extra", "min_size=20", "density_threshold=0.1")
    rmb.run(a, load=load, segment_fn=segment)
    import tifffile

    for k in (1, 2):
        masks = tifffile.imread(out / f"B{k:02d}_masks.tif")
        assert masks.max() == 6  # A, B, D, E, F, G; the dim nucleus C stays below half of the range
    with open(out / "segment_log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["status"] for r in rows] == ["ok", "ok"] and rows[0]["shape"] == "32x96x96"
    assert set(rows[0]) == set(rmb.LOG_FIELDS)
    params = json.loads((out / "run_params.json").read_text())
    assert params["normalization"]["low"] == 113.0 and params["normalization"]["source"].endswith("[S1]")
    assert params["generate_kwargs"] == {"foreground_threshold": 0.4, "min_size": 20, "density_threshold": 0.1}
    lo, hi = calls[0]["bounds"]
    assert lo.shape == hi.shape == (1, 1, 1) and lo.dtype == np.float32
    assert calls[0]["embedding_path"].name == "B01.zarr"
    assert not (out / "_embeddings").exists()  # removed after the run
    # a second run skips blocks that are done
    rmb.run(a, load=load, segment_fn=segment)
    assert len(calls) == 2


def test_block_normalization_and_errors(tmp_path):
    src = blocks(tmp_path, n=1)
    load, segment, calls = fake_engine()
    rmb.run(args("--input", str(src), "--out", str(tmp_path / "o"), "--norm", "block"), load=load, segment_fn=segment)
    assert calls[0]["bounds"] is None and calls[0]["embedding_path"] is None
    params = json.loads((tmp_path / "o" / "run_params.json").read_text())
    assert params["normalization"].startswith("per block")
    two = tmp_path / "two.json"
    two.write_text(json.dumps({"S1": {"low": 1, "high": 2}, "S2": {"low": 1, "high": 3}}))
    with pytest.raises(SystemExit):
        rmb.resolve_bounds(args("--input", "x", "--out", "y", "--norm-json", str(two)))
    assert rmb.resolve_bounds(args("--input", "x", "--out", "y", "--norm-json", str(two), "--sample", "S2"))[1] == 3
    with pytest.raises(SystemExit):
        rmb.resolve_bounds(args("--input", "x", "--out", "y"))
    with pytest.raises(SystemExit):
        rmb.resolve_bounds(args("--input", "x", "--out", "y", "--norm-range", "500", "100"))


def test_a_failing_block_is_logged_and_skipped(tmp_path):
    src = blocks(tmp_path)
    load, segment, _ = fake_engine()

    def flaky(engine, img, a, bounds, emb):
        if not hasattr(flaky, "done"):
            flaky.done = True
            raise RuntimeError("CUDA out of memory")
        return segment(engine, img, a, bounds, emb)

    out = tmp_path / "o"
    rmb.run(args("--input", str(src), "--out", str(out), "--norm-range", "113", "2100"), load=load, segment_fn=flaky)
    with open(out / "segment_log.csv", newline="") as f:
        status = [r["status"] for r in csv.DictReader(f)]
    assert status[0].startswith("error: CUDA out of memory") and status[1] == "ok"
    assert not (out / "B01_masks.tif").exists() and (out / "B02_masks.tif").exists()


def test_bounds_have_micro_sams_format():
    norm = pytest.importorskip("micro_sam.v2.normalization")
    vol = np.random.default_rng(0).integers(100, 3000, (8, 32, 32)).astype(np.uint16)
    ref = norm.compute_percentile_bounds(vol)  # what micro_sam computes for a ZYX volume itself
    ours = rmb.norm_bounds(113.0, 2100.0)
    assert [b.shape for b in ours] == [b.shape for b in ref]
    # as micro_sam's video predictor loads a frame: stacked to RGB, normalized with the volume's bounds
    frame = np.stack([vol[3]] * 3, axis=-1)
    got = norm.normalize_raw(frame, axis=(0, 1), bounds=ours)
    assert got.shape == frame.shape
    np.testing.assert_allclose(got, np.clip((frame - 113.0) / (2100.0 - 113.0 + 1e-7), 0, 1), rtol=1e-5)
