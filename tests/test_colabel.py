"""colabel-cells on a synthetic three-channel Luxendo volume with known answers.

Nuclei sit in the lower part of the volume (the "tissue"); half are EdU+ (bright and dim,
as EdU varies through S phase, with punctate texture) and the rest show faintly in the EdU
channel, and Sox9 and Olig2 are each expressed
by a known subset. Everything dims with depth and carries Poisson noise.
"""
import json

import h5py
import numpy as np
import pandas as pd
import pytest

from napari_cellposesam import colabel

SHAPE = (40, 176, 176)  # (Z, Y, X)
VOXEL = (2.0, 0.5, 0.5)  # µm
DIAM = 8.0
CHANNELS = ("EdU", "Sox9", "Olig2")


def _pyramid(data, f):
    fz, fy, fx = f
    z, y, x = (s // k for s, k in zip(data.shape, f))
    return data[: z * fz, : y * fy, : x * fx].reshape(z, fz, y, fy, x, fx).mean(axis=(1, 3, 5)).astype(np.uint16)


def make_dataset(folder, seed=0):
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.meshgrid(*[np.arange(s) * v for s, v in zip(SHAPE, VOXEL)], indexing="ij")
    tissue = yy < 60  # µm: the rest is empty background
    centres = []
    for z in np.arange(8, SHAPE[0] * VOXEL[0] - 6, 14.0):
        for y in np.arange(7, 58, 14.0):
            for x in np.arange(7, SHAPE[2] * VOXEL[2] - 6, 14.0):
                centres.append((z, y, x) + rng.uniform(-2, 2, 3))
    centres = np.array(centres)
    n = len(centres)
    truth = pd.DataFrame(centres, columns=["z_um", "y_um", "x_um"])
    truth["EdU"] = rng.random(n) < 0.5
    truth["Sox9"] = rng.random(n) < 0.4
    truth["Olig2"] = rng.random(n) < 0.3
    edu_level = np.where(rng.random(n) < 0.5, 900.0, 350.0)  # bright and dim S-phase cells

    vols = {c: np.where(tissue, 120.0, 15.0) for c in CHANNELS}
    r = DIAM / 2
    for i, (cz, cy, cx) in enumerate(centres):
        d = np.sqrt(((zz - cz) / r) ** 2 + ((yy - cy) / r) ** 2 + ((xx - cx) / r) ** 2)
        inside = d <= 1
        soft = np.clip(1.2 - d, 0, 1)[inside]
        vols["Sox9"][inside] += soft * (700 if truth.at[i, "Sox9"] else 10)
        vols["Olig2"][inside] += soft * (500 if truth.at[i, "Olig2"] else 10)
        if truth.at[i, "EdU"]:
            puncta = rng.gamma(2.0, 0.5, inside.sum())  # replication foci
            vols["EdU"][inside] += soft * edu_level[i] * puncta
        else:  # EdU- nuclei still show faintly (autofluorescence, nonspecific click signal)
            vols["EdU"][inside] += soft * 30
    atten = np.exp(-zz / 120.0)  # light-sheet depth attenuation
    files = {}
    for c in CHANNELS:
        data = rng.poisson(vols[c] * atten).astype(np.uint16)
        meta = {"processingInformation": {"voxel_size_um": {"width": VOXEL[2], "height": VOXEL[1], "depth": VOXEL[0]},
                                          "channel_description": c}}
        p = folder / f"{c}.lux.h5"
        with h5py.File(p, "w") as f:
            f.create_dataset("Data", data=data, chunks=(8, 64, 64))
            f.create_dataset("Data_2_2_1", data=_pyramid(data, (1, 2, 2)))
            f.create_dataset("Data_4_4_2", data=_pyramid(data, (2, 4, 4)))
            f.create_dataset("metadata", data=json.dumps(meta))
        files[c] = p
    return files, truth


def _match(cells, truth, tol=DIAM / 2):
    from scipy.spatial import cKDTree

    tree = cKDTree(truth[["z_um", "y_um", "x_um"]].to_numpy())
    d, j = tree.query(cells[["z_um", "y_um", "x_um"]].to_numpy())
    return np.where(d <= tol, j, -1)


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    folder = tmp_path_factory.mktemp("lux")
    files, truth = make_dataset(folder)
    out = folder / "out"
    argv = ["run", "--ref", f"EdU={files['EdU']}", "--marker", f"Sox9={files['Sox9']}",
            "--marker", f"Olig2={files['Olig2']}", "--out", str(out), "--nucleus-diameter-um", str(DIAM),
            "--block", "16", "64", "64", "--workers", "1", "--null-per-block", "100"]
    assert colabel.main(argv) == 0
    return out, truth, argv


def test_detects_edu_nuclei(result):
    """every EdU+ nucleus becomes a candidate, once; nothing comes from the tissue edge"""
    out, truth, _ = result
    cells = pd.read_csv(out / "candidates.csv")
    j = _match(cells, truth)
    assert (j >= 0).all(), cells[j < 0]  # no candidates off nuclei (e.g. the tissue surface)
    assert len(set(j)) == len(j), "a nucleus was counted twice"
    found = set(j)
    recall = np.mean([k in found for k in truth.index[truth["EdU"]]])
    assert recall >= 0.97, recall


def test_provisional_calls(result):
    """the automatic threshold (null rule with its fold floor) keeps dim EdU+ nuclei and drops
    faint EdU- ones, even before calibration"""
    out, truth, _ = result
    cells = pd.read_csv(out / "cells.csv")
    j = _match(cells, truth)
    assert (cells["EdU_pos"].to_numpy() == truth["EdU"].to_numpy()[j]).all()
    s = json.loads((out / "summary.json").read_text())
    assert s["thresholds"]["EdU"]["method"] == "null" and s["calibrated"] == []


def test_marker_calls(result):
    out, truth, _ = result
    cells = pd.read_csv(out / "cells.csv")
    pos = cells[cells["EdU_pos"]]
    j = _match(pos, truth)
    ok = j >= 0
    for m in ("Sox9", "Olig2"):
        acc = np.mean(pos[f"{m}_pos"].to_numpy()[ok] == truth[m].to_numpy()[j[ok]])
        assert acc >= 0.95, (m, acc)
    s = json.loads((out / "summary.json").read_text())
    assert s["n_ref_positive"] == len(pos)
    assert sum(c["n"] for c in s["classes"].values()) == len(pos)
    assert (out / "scores.png").exists()


def test_tissue_mask_and_resume(result, caplog):
    out, _, argv = result
    blocks = sorted((out / "blocks").glob("*.cells.csv"))
    n_total = np.prod([-(-s // b) for s, b in zip(SHAPE, (16, 64, 64))])
    assert 0 < len(blocks) < n_total  # empty background blocks were skipped
    before = pd.read_csv(out / "candidates.csv")
    caplog.set_level("INFO")
    assert colabel.main(["detect", *argv[1:]]) == 0
    assert "0 to do" in caplog.text
    pd.testing.assert_frame_equal(before, pd.read_csv(out / "candidates.csv"))


def test_changed_settings_never_reuse_blocks(result, tmp_path):
    """old detections are never passed off as detections made with new settings"""
    _, _, argv = result
    out = tmp_path / "out"
    detect = ["detect", *argv[1:]]
    detect[detect.index("--out") + 1] = str(out)
    assert colabel.main(detect) == 0
    before = pd.read_csv(out / "candidates.csv")
    params = (out / "params.json").read_text()

    changed = list(detect)
    changed[changed.index("--nucleus-diameter-um") + 1] = "6"
    changed[changed.index("--block") + 1:changed.index("--block") + 4] = ["40", "96", "96"]
    with pytest.raises(SystemExit, match="nucleus_diameter_um: 8.0 -> 6.0"):
        colabel.main(changed)
    assert (out / "params.json").read_text() == params  # still describes the blocks there
    pd.testing.assert_frame_equal(before, pd.read_csv(out / "candidates.csv"))

    # --restart leaves nothing of the old run: same result as a new folder
    assert colabel.main([*changed, "--restart"]) == 0
    fresh = list(changed)
    fresh[fresh.index("--out") + 1] = str(tmp_path / "fresh")
    assert colabel.main(fresh) == 0
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "fresh" / "candidates.csv"),
                                  pd.read_csv(out / "candidates.csv"))


def test_reclassify_with_manual_threshold(result):
    out, _, _ = result
    assert colabel.main(["classify", "--out", str(out), "--threshold", "Sox9=1000"]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["per_marker"]["Sox9"]["n"] == 0 and s["thresholds"]["Sox9"]["method"] == "manual"
    assert colabel.main(["classify", "--out", str(out)]) == 0  # back to the defaults


def _score_like_truth(out, name, truth):
    sheet = pd.read_csv(out / f"{name}.csv")
    j = _match(sheet, truth)
    for c in CHANNELS:  # a perfect annotator: the ground truth
        sheet[c] = [int(truth.at[k, c]) if k >= 0 else 0 for k in j]
    sheet.to_csv(out / f"{name}.csv", index=False)


def test_calibrate_and_validate(result):
    out, truth, _ = result
    assert colabel.main(["review", "--out", str(out), "--n", "40"]) == 0
    sheet = pd.read_csv(out / "review.csv")
    assert set(CHANNELS) <= set(sheet.columns) and "class" not in sheet.columns
    assert sheet["review_id"].tolist() == list(range(1, len(sheet) + 1))
    _score_like_truth(out, "review", truth)
    assert colabel.main(["calibrate", "--out", str(out)]) == 0
    cal = json.loads((out / "calibration.json").read_text())
    assert set(cal["thresholds"]) == set(CHANNELS)
    assert colabel.main(["classify", "--out", str(out)]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["calibrated"] == sorted(CHANNELS)

    # the calibrated calls match the truth on every cell, including faint EdU- nuclei
    cells = pd.read_csv(out / "cells.csv")
    j = _match(cells, truth)
    assert (j >= 0).all()
    assert (cells["EdU_pos"].to_numpy() == truth["EdU"].to_numpy()[j]).mean() >= 0.97
    pos = cells["EdU_pos"].to_numpy()
    for m in ("Sox9", "Olig2"):
        assert (cells[f"{m}_pos"].to_numpy()[pos] == truth[m].to_numpy()[j[pos]]).mean() >= 0.95

    # an independent validation round never repeats calibration cells
    assert colabel.main(["review", "--out", str(out), "--name", "validation", "--n", "30"]) == 0
    a = set(pd.read_csv(out / "review_key.csv")["cell_id"])
    b = set(pd.read_csv(out / "validation_key.csv")["cell_id"])
    assert b and not a & b
    _score_like_truth(out, "validation", truth)
    colabel.main(["agreement", "--out", str(out), "--name", "validation"])
    agr = json.loads((out / "agreement_validation.json").read_text())
    for c in CHANNELS:  # the small synthetic volume leaves some rounds without one of the classes
        assert agr[c]["agreement_pct"] >= 95, (c, agr[c])
        assert np.isnan(agr[c]["kappa"]) or agr[c]["kappa"] >= 0.85, (c, agr[c])
    with pytest.raises(SystemExit):  # never overwrite a scored sheet by accident
        colabel.main(["review", "--out", str(out)])


def test_combine(result, tmp_path):
    out, _, _ = result
    assert colabel.main(["combine", str(out), "--out", str(tmp_path / "all.csv")]) == 0
    row = pd.read_csv(tmp_path / "all.csv").iloc[0]
    assert row["n_ref_positive"] > 0 and "% Sox9+" in row.index


def test_geometry_is_anisotropic():
    g = colabel.geometry((2.0, 0.5, 0.5), 8.0, 0.6, (1.5, 2.5))
    assert np.allclose(g["r"], (2, 8, 8))
    ext = np.abs(g["sphere"]).max(axis=0)
    assert ext[0] < ext[1] == ext[2]
