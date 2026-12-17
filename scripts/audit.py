# splits, classifier and bootstrap
from itertools import combinations

import numpy as np
from sklearn.model_selection import StratifiedKFold

KEYS = ["classical", "phase", "real", "virtual"]


# strict keeps fields whole
def folds(groups, y, strict=True):
    if not strict:
        yield from StratifiedKFold(3, shuffle=True, random_state=2026).split(groups, y)
        return
    ids, first = np.unique(groups, return_index=True)
    if not all(len(set(y[groups == g])) == 1 for g in ids):
        raise ValueError("a field can only have one condition")
    for train, test in StratifiedKFold(3, shuffle=True, random_state=2026).split(
        ids, y[first]
    ):
        yield (
            np.flatnonzero(np.isin(groups, ids[train])),
            np.flatnonzero(np.isin(groups, ids[test])),
        )


# scaled on training only
def fold_score(x, y, train, test):
    a = x[train].astype(float)
    scale = a.std(0)
    scale[scale < 1e-8] = 1
    centroids = [(a[y[train] == i] / scale).mean(0) for i in (0, 1)]
    direction = centroids[1] - centroids[0]
    return ((x[test] / scale - np.mean(centroids, axis=0)) @ direction) / len(direction)


def predict(x, y, g, strict=True):
    out = np.full(len(y), np.nan)
    for train, test in folds(g, y, strict):
        out[test] = fold_score(x, y, train, test)
    if not np.isfinite(out).all():
        raise ValueError("some patches got no valid score")
    return out


# holm correction
def holm(p):
    p = np.asarray(p)
    idx = p.argsort()
    out = np.zeros(len(p))
    out[idx] = np.minimum(1, np.maximum.accumulate(p[idx] * np.arange(len(p), 0, -1)))
    return out


def pair_matrix(y, g, scores):
    # AUROC per field pair
    def auc(pos, neg):
        diff = scores[g == pos, None] - scores[g == neg]
        return np.mean(diff > 0) + 0.5 * np.mean(diff == 0)

    return np.array(
        [[auc(i, j) for j in np.unique(g[y == 0])] for i in np.unique(g[y == 1])]
    )


# resample whole fields
def bootstrap(matrix):
    rng = np.random.default_rng(2026)
    i = rng.integers(matrix.shape[0], size=(5000, matrix.shape[0], 1))
    j = rng.integers(matrix.shape[1], size=(5000, 1, matrix.shape[1]))
    return matrix[i, j].mean((1, 2))


def nulls(features, y, g):
    # only 20 assignments exist
    ids, first = np.unique(g, return_index=True)
    assignments = list(combinations(ids, int(y[first].sum())))
    rng = np.random.default_rng(2026)
    samples = rng.integers(len(assignments), size=1000)
    null = []
    for positives in assignments:
        pseudo = np.isin(g, positives).astype(int)
        null.append(
            [
                pair_matrix(pseudo, g, predict(features[k], pseudo, g)).mean()
                for k in KEYS
            ]
        )
    return np.array(null)[samples], np.array(null), assignments, samples


def interval(x):
    return np.percentile(x, [2.5, 97.5])


def load_features(data):
    from weights import CACHE

    blocks = {k: [] for k in KEYS}
    for sample, rows in data.groupby("sample", sort=False):
        with np.load(CACHE / (sample + "_features.npz")) as f:
            for k in KEYS:
                if len(f[k]) != len(rows):
                    raise ValueError("the features and the cell table do not match")
                blocks[k].append(f[k])
    return {k: np.concatenate(b) for k, b in blocks.items()}
