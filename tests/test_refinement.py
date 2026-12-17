# tests for sensitivity checks
# usage: python -m pytest -q
import numpy as np
import pytest
from correspondence import paired, residual
from fold_sensitivity import all_matchings
from audit import fold_score
from sklearn.metrics import roc_auc_score
from weights import CACHE


def test_matchings_and_scores():
    groups = np.repeat(np.arange(6), [2, 3, 4, 5, 6, 7])
    y = (groups >= 3).astype(int)
    x = np.arange(len(y))[:, None].astype(float)
    result = all_matchings(x, y, groups)
    assert result.pairs.nunique() == 6
    assert np.all(result.within == 1)
    assert set(result.pairs.str.split("|", regex=False).explode().value_counts()) == {2}
    assert np.all(all_matchings(x * 0, y, groups).pooled == 0.5)
    with pytest.raises(ValueError):
        all_matchings(x[2:], y[2:], groups[2:])


def test_pair_concordance_with_real_features():
    path = CACHE / "Mock_0_t0_features.npz"
    if not path.exists():
        pytest.skip("Requires full run")
    import pandas as pd
    from audit import load_features
    from pathlib import Path

    if not Path("results/oof.tsv").exists():
        pytest.skip("Requires full run")
    data = pd.read_table("results/oof.tsv")
    x = load_features(data)["virtual"]
    groups = data.fov.to_numpy()
    y = (data.condition == "ZIKV").to_numpy(int)
    scores = []
    for p in np.unique(groups[y == 1]):
        for n in np.unique(groups[y == 0]):
            held = np.isin(groups, [p, n])
            z = fold_score(x, y, ~held, held)
            scores.append(roc_auc_score(y[held], z))
    assert all_matchings(x, y, groups).within.mean() == pytest.approx(np.mean(scores))


def test_correspondence():
    a = np.eye(3)
    assert paired(a, a) == pytest.approx((1, 0))
    assert paired(a, a[::-1]) == pytest.approx((1 / 3, 1 / 3))
    assert np.isnan(paired(a[:1], a[:1])[1])
    with pytest.raises(ValueError):
        paired(a, a[:1])


def test_residual():
    x = np.arange(24).reshape(6, 4) ** 2
    for axis in [0, 1]:
        np.testing.assert_allclose(residual(x).mean(axis), 0, atol=1e-10)
    with pytest.raises(ValueError):
        residual(x[:5])
