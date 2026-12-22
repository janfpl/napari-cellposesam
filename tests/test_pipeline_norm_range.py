"""cellpose_pipeline.py segment and evaluate: --norm-range gives Cellpose fixed intensities (lowhigh)."""
import pytest

from . import _eval_synthetic  # noqa: F401  (puts scripts/ on sys.path)

import cellpose_pipeline as cp  # noqa: E402


def parse(*argv):
    parser, _ = cp.build_parser()
    return parser.parse_args(list(argv))


def test_norm_range_sets_lowhigh():
    a = parse("segment", "--input", "x", "--out", "y", "--do-3d", "--anisotropy", "3.08", "--norm-range", "113", "2100")
    assert cp.normalize_arg(a) == {"lowhigh": [113.0, 2100.0]}
    kw = cp.segment_eval_kwargs(a)
    assert kw["normalize"] == {"lowhigh": [113.0, 2100.0]}
    assert kw["do_3D"] and kw["z_axis"] == 0 and kw["anisotropy"] == 3.08
    assert cp.normalize_arg(parse("evaluate", "--norm-range", "1", "2")) == {"lowhigh": [1.0, 2.0]}


def test_other_normalization_unchanged():
    assert cp.normalize_arg(parse("segment")) is True
    a = parse("segment", "--norm-percentile", "2", "98", "--tile-norm", "128")
    assert cp.normalize_arg(a) == {"tile_norm_blocksize": 128, "percentile": [2.0, 98.0]}


@pytest.mark.parametrize("extra", [["--norm-percentile", "1", "99"], ["--tile-norm", "128"]])
def test_norm_range_refuses_what_cellpose_would_ignore(extra):
    # cellpose 4 skips percentile and tile normalisation once lowhigh is set
    with pytest.raises(SystemExit):
        cp.normalize_arg(parse("segment", "--norm-range", "100", "2000", *extra))


def test_norm_range_needs_high_above_low():
    with pytest.raises(SystemExit):
        cp.normalize_arg(parse("segment", "--norm-range", "2000", "100"))
