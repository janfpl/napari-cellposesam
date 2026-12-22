"""scripts/eval_blocks.py: block placement, cutting at pyramid levels, the alignment check and norm.json."""
import json

import numpy as np
import pytest

from ._eval_synthetic import VOXEL_UM, make_lux_h5, pyramid

import cellpose_pipeline as cp  # noqa: E402  (scripts/ is on sys.path via _eval_synthetic)
import eval_blocks as eb  # noqa: E402

BLOCK = (16, 48, 48)
MARGIN = (8, 16, 16)


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    d = tmp_path_factory.mktemp("edu")
    h5 = d / "S1.lux.h5"
    data, labels = make_lux_h5(h5)
    cp.main(["make-mask", "--input", str(h5), "--out", str(d / "mask" / "tissue.tif"), "--max-size", "64"])
    cp.main(["make-mask", "--input", str(h5), "--out", str(d / "mask" / "spots.tif"), "--spots", "900",
             "--pool", "4", "8", "8", "--min-voxels", "4"])
    return d, h5, data, labels


def place(d, h5, out, *extra):
    eb.main(["place", "--input", str(h5), "--tissue-mask", str(d / "mask" / "tissue.tif"),
             "--spot-mask", str(d / "mask" / "spots.tif"), "--out", str(out),
             "--block", *map(str, BLOCK), "--gap", *map(str, MARGIN), "--n-dense", "2", "--n-medium", "1",
             "--n-sparse", "1", "--n-empty", "1", "--n-tune", "2", "--seed", "3", *extra])


@pytest.fixture(scope="module")
def placed(sample):
    d, h5, data, labels = sample
    out = d / "blocks.csv"
    place(d, h5, out, "--add", "tune:report:40,96,8:24,48,48", "--add", "test:hard:72,136,104")
    return out


def test_place_strata_and_rules(sample, placed):
    d, h5, data, labels = sample
    rows = eb.read_blocks(placed)
    by_role = {}
    for r in rows:
        by_role.setdefault(r["role"], []).append(r)
    test = by_role["test"]
    assert sorted(r["stratum"] for r in test) == ["dense", "dense", "empty", "hard", "medium", "sparse"]
    assert len(by_role["tune"]) == 2  # --n-tune 2: the added one and one drawn
    assert {r["id"] for r in test} == {f"B{k:02d}" for k in range(1, 7)}
    for r in rows:
        assert np.all(r["origin"] >= 0) and np.all(r["origin"] + r["size"] <= data.shape)
        if r["source"] == "random":
            assert np.all(r["origin"] % 8 == 0)
            assert r["stratum"] == r["density"]  # drawn blocks belong to the stratum they were drawn for
            assert float(r["tissue_frac"]) >= 0.9
        assert r["sample"] == "S1" and r["seed"] == "3"
    for r in test:
        n_true = len(np.unique(labels[tuple(slice(o, o + s) for o, s in zip(r["origin"], r["size"]))])) - 1
        if r["stratum"] == "empty":
            assert float(r["spot_frac"]) == 0 and n_true == 0
        if r["stratum"] == "dense":
            assert n_true >= 4
    # no two blocks closer than the gap
    for i, a in enumerate(rows):
        others = [{"origin": b["origin"], "size": b["size"]} for b in rows[i + 1:]]
        assert not eb.too_close(a["origin"], a["size"], others, MARGIN) or a["source"] == "manual"
    assert (d / "blocks_qc.png").exists() and (d / "blocks_place_params.json").exists()


def test_place_is_frozen_but_can_append(sample, placed, tmp_path):
    d, h5, data, labels = sample
    with pytest.raises(SystemExit):
        place(d, h5, placed)
    out = tmp_path / "blocks.csv"
    out.write_text(placed.read_text())
    eb.main(["place", "--input", str(h5), "--tissue-mask", str(d / "mask" / "tissue.tif"),
             "--spot-mask", str(d / "mask" / "spots.tif"), "--out", str(out), "--append",
             "--block", *map(str, BLOCK), "--gap", *map(str, MARGIN), "--n-dense", "1", "--n-medium", "0",
             "--n-sparse", "0", "--n-empty", "0", "--n-tune", "0", "--seed", "9"])
    rows = eb.read_blocks(out)
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) == len(eb.read_blocks(placed)) + 1
    new = rows[-1]
    assert new["id"] == "B07" and new["seed"] == "9" and new["stratum"] == "dense"
    others = [{"origin": r["origin"], "size": r["size"]} for r in rows[:-1]]
    assert not eb.too_close(new["origin"], new["size"], others, MARGIN)  # appended blocks keep clear of old ones


def test_cut_levels_sidecars_and_alignment(sample, placed):
    d, h5, data, labels = sample
    out = d / "eval"
    eb.main(["cut", "--input", str(h5), "--blocks", str(placed), "--out", str(out),
             "--margin", *map(str, MARGIN), "--levels", "L0", "L2", "Data_2_2_1"])
    import tifffile

    l2 = pyramid(data, (2, 2, 2))
    report = json.loads((out / "cut_report.json").read_text())
    assert report["summary"]["shifted"] == []
    for r in eb.read_blocks(placed):
        o, s, bid = r["origin"], r["size"], r["id"]
        lo = np.maximum(o - MARGIN, 0)
        hi = np.minimum(o + s + MARGIN, data.shape)
        img0 = tifffile.imread(out / "images" / "L0" / f"{bid}.tif")
        np.testing.assert_array_equal(img0, data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
        side0 = json.loads((out / "images" / "L0" / f"{bid}.json").read_text())
        off, shp = side0["inner_offset"], side0["inner_shape"]
        inner = img0[off[0]:off[0] + shp[0], off[1]:off[1] + shp[1], off[2]:off[2] + shp[2]]
        np.testing.assert_array_equal(inner, data[o[0]:o[0] + s[0], o[1]:o[1] + s[1], o[2]:o[2] + s[2]])
        np.testing.assert_array_equal(tifffile.imread(out / "annotate" / f"{bid}.tif"), inner)
        side2 = json.loads((out / "images" / "L2" / f"{bid}.json").read_text())
        assert side2["dataset"] == "Data_2_2_2" and side2["factor"] == [2, 2, 2]
        assert side2["voxel_um"] == pytest.approx([2 * v for v in VOXEL_UM])
        p2, q2 = np.array(side2["padded_origin"]), np.array(side2["padded_shape"])
        img2 = tifffile.imread(out / "images" / "L2" / f"{bid}.tif")
        np.testing.assert_array_equal(img2, l2[p2[0]:p2[0] + q2[0], p2[1]:p2[1] + q2[1], p2[2]:p2[2] + q2[2]])
        assert np.all(np.array(side2["inner_origin"]) * 2 == o)
        # Luxendo's Data_2_2_1 halves x and y and keeps every plane
        side21 = json.loads((out / "images" / "Data_2_2_1" / f"{bid}.json").read_text())
        assert side21["factor"] == [1, 2, 2]
        assert side21["padded_shape"][0] == side0["padded_shape"][0]
        assert report["blocks"][bid]["L2"]["alignment"]["status"] == "ok"
        assert report["blocks"][bid]["Data_2_2_1"]["alignment"]["status"] == "ok"
    # the annotation block records the voxel size for Fiji
    with tifffile.TiffFile(out / "annotate" / "B01.tif") as tf:
        assert tf.imagej_metadata["spacing"] == pytest.approx(VOXEL_UM[0])


def test_alignment_check_finds_a_shifted_level(tmp_path):
    h5 = tmp_path / "S2.lux.h5"
    make_lux_h5(h5, shift_l2=(0, 0, 1))
    blocks = tmp_path / "blocks.csv"
    eb.write_blocks(blocks, [{"id": "B01", "role": "test", "stratum": "dense", "z0": 32, "y0": 24, "x0": 48,
                              "size_z": 16, "size_y": 48, "size_x": 48, "sample": "S2"}])
    eb.main(["cut", "--input", str(h5), "--blocks", str(blocks), "--out", str(tmp_path / "eval"),
             "--margin", *map(str, MARGIN)])
    chk = json.loads((tmp_path / "eval" / "cut_report.json").read_text())["blocks"]["B01"]["L2"]["alignment"]
    assert chk["status"] == "shifted" and chk["best_shift"] == [0, 0, 1]


def test_block_geometry_clips_at_the_volume_edge():
    geo = eb.block_geometry(np.array([0, 8, 176]), np.array([16, 48, 16]), np.array(MARGIN), (2, 2, 2),
                            np.array([48, 96, 96]))
    assert geo["padded_origin"] == [0, 0, 80]
    assert geo["inner_offset"] == [0, 4, 8]
    assert geo["inner_shape"] == [8, 24, 8]
    assert geo["padded_shape"] == [12, 36, 16]
    assert geo["exact"]


def test_norm_matches_the_planner_rule(sample, tmp_path):
    d, h5, data, labels = sample
    out = tmp_path / "norm.json"
    eb.main(["norm", "--input", str(h5), "--out", str(out)])
    entry = json.loads(out.read_text())["S1"]
    # plan.py: the first (finest) level with <= 100 M voxels and a y factor >= 2, here Data_2_2_1
    assert entry["coarse_level"] == "Data_2_2_1"
    coarse = pyramid(data, (1, 2, 2))
    mask, _ = eb.plan_tissue_mask(coarse)
    assert entry["low"] == pytest.approx(np.percentile(coarse, 1))
    assert entry["high"] == pytest.approx(np.percentile(coarse[mask], 99.25))
    assert 80 < entry["low"] < 200 and 1500 < entry["high"] < 2300
    assert 0.7 < entry["tissue_fraction"] < 0.95
    # stored per sample: other samples stay, different bounds need --overwrite
    eb.main(["norm", "--set", "100", "2000", "--sample", "S9", "--out", str(out)])
    assert set(json.loads(out.read_text())) == {"S1", "S9"}
    with pytest.raises(SystemExit):
        eb.main(["norm", "--set", "50", "2000", "--sample", "S9", "--out", str(out)])
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"input": {"path": "x/S7.lux.h5"}, "cellpose": {"normalize": [120.5, 1999.0]}}))
    eb.main(["norm", "--from-job", str(job), "--out", str(out)])
    assert json.loads(out.read_text())["S7"]["low"] == 120.5


def test_cut_labels(sample, placed, tmp_path):
    d, h5, data, labels = sample
    import tifffile

    tifffile.imwrite(tmp_path / "labels.tif", labels)
    tifffile.imwrite(tmp_path / "labels_l2.tif", labels[::2, ::2, ::2])
    eb.main(["cut-labels", "--input", str(tmp_path / "labels.tif"), "--blocks", str(placed),
             "--out", str(tmp_path / "L0")])
    eb.main(["cut-labels", "--input", str(tmp_path / "labels_l2.tif"), "--blocks", str(placed),
             "--out", str(tmp_path / "L2"), "--level", "L2"])
    for r in eb.read_blocks(placed):
        o, s = r["origin"], r["size"]
        got = tifffile.imread(tmp_path / "L0" / f"{r['id']}_masks.tif")
        np.testing.assert_array_equal(got, labels[o[0]:o[0] + s[0], o[1]:o[1] + s[1], o[2]:o[2] + s[2]])
        got2 = tifffile.imread(tmp_path / "L2" / f"{r['id']}_masks.tif")
        assert got2.shape == tuple(int(v) for v in (s + 1) // 2)
