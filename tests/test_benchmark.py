# tests for the pipeline
# usage: python -m pytest -q
import json

import numpy as np
import pytest
from audit import KEYS, bootstrap, folds, holm, pair_matrix, nulls
from metrics import overlap, spectral_pcc
from subset import checked_metadata, design
from weights import CACHE, digest


def test_spectral_pcc():
    with np.load(CACHE / "Mock_0_t0.npz") as tile:
        a = tile["real"][:, ::4, ::4].astype(float)
    assert spectral_pcc(a, a) == pytest.approx(1)
    assert spectral_pcc(a, 3 * a + 17) == pytest.approx(1)
    assert spectral_pcc(a, -a) == pytest.approx(-1)
    assert abs(spectral_pcc(a, np.roll(a, 17, axis=1))) < 0.99
    assert np.isnan(spectral_pcc(a, a - a.mean() * 0 - a))
    with pytest.raises(ValueError):
        spectral_pcc(a, a[:4])


def test_registration_on_real_crop():
    from verify import valid_ncc

    with np.load(CACHE / "Mock_0_t0.npz") as tile:
        a = tile["real"][:, ::8, ::8].astype(float)
    b = a[2:12, 4:40, 3:38]
    scores = valid_ncc(a, b)
    assert np.unravel_index(scores.argmax(), scores.shape) == (2, 4, 3)
    assert scores.max() == pytest.approx(1)
    assert scores[0, 0, 0] == pytest.approx(
        np.corrcoef(a[:10, :36, :35].ravel(), b.ravel())[0, 1]
    )


def test_overlap():
    a = np.array([True, True, False, False])
    b = np.array([True, False, True, False])
    assert overlap(a, b) == pytest.approx((0.5, 1 / 3))
    assert overlap(a, ~a) == (0, 0)
    assert overlap(a, a) == (1, 1)
    assert np.isnan(overlap(a & ~a, a & ~a)).all()


def test_disjoint():
    g = np.repeat(np.arange(6), [5, 6, 7, 8, 9, 10])
    y = (g >= 3).astype(int)
    seen = []
    for train, test in folds(g, y):
        assert set(g[train]).isdisjoint(g[test])
        assert len(set(y[test])) == 2
        seen.extend(test)
    assert sorted(seen) == list(range(len(g)))
    assert any(set(g[i]) & set(g[j]) for i, j in folds(g, y, False))
    y[0] = 1
    with pytest.raises(ValueError):
        list(folds(g, y))


def test_controls():
    y = np.repeat([0, 0, 1, 1], 3)
    groups = np.repeat(list("abcd"), 3)
    assert np.all(bootstrap(pair_matrix(y, groups, y)) == 1)
    assert np.all(bootstrap(pair_matrix(y, groups, y * 0)) == 0.5)
    assert holm([0.02, 0.001, 0.45, 0.06]) == pytest.approx([0.06, 0.004, 0.45, 0.12])


def test_ome():
    sample = json.loads((CACHE / "Mock_0_t0.json").read_text())
    assert json.loads(sample["shape"]) == [10, 3, 48, 640, 960]
    assert sample["dtype"] == "float32"
    path = CACHE / "Mock_0_t0.npz"
    assert sample["crop_sha256"] == digest(path)
    with np.load(path) as tile:
        for x in ("phase", "real"):
            assert tile[x].shape == (15, 384, 384)
            assert tile[x].dtype == np.float32
    for shape, dtype in [
        ([3, 10, 48, 640, 960], "float32"),
        ([10, 3, 48, 640, 960], "uint16"),
    ]:
        with pytest.raises(ValueError):
            checked_metadata(dict(shape=shape, data_type=dtype), {}, False)
    assert len(list(design(False))) == 26
    assert len(list(design(True))) == 1


def test_permutation_design():
    g = np.repeat(np.arange(6), 2)
    y = (g >= 3).astype(int)
    x = np.arange(len(g))[:, None]
    null, exact, labels, draws = nulls(dict.fromkeys(KEYS, x), y, g)
    assert len(labels) == len(set(labels)) == 20
    assert all(len(row) == 3 for row in labels)
    assert null.shape == (1000, 4)
    np.testing.assert_array_equal(null, exact[draws])
    assert np.all((0 <= exact) & (exact <= 1))


def test_hek_channels_and_scale():
    labels = [
        "Phase",
        "Organelle",
        "Membrane",
        "Nuclei-prediction",
        "Membrane-prediction",
        "Nuclei-segmentation",
        "Membrane-segmentation",
        "Brightfield",
    ]
    meta = dict(shape=[32, 8, 100, 1569, 1304], dtype="<f4")
    scale = [1, 1, 0.205, 0.116, 0.116]
    ds = dict(path="0", coordinateTransformations=[dict(type="scale", scale=scale)])
    axes = [dict(name=k, unit="micrometer") for k in "TCZYX"]
    channels = [dict(label=k) for k in labels]
    attrs = dict(
        omero=dict(channels=channels), multiscales=[dict(axes=axes, datasets=[ds])]
    )
    assert checked_metadata(meta, attrs, True) == labels
    channels[1], channels[3] = channels[3], channels[1]
    with pytest.raises(ValueError, match="channel"):
        checked_metadata(meta, attrs, True)
    channels[1], channels[3] = channels[3], channels[1]
    scale[-1] *= 2
    with pytest.raises(ValueError, match="spacing"):
        checked_metadata(meta, attrs, True)
